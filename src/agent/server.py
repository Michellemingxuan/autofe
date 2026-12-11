"""The backend the frontend talks to.

    PYTHONPATH=src python -m agent.server -c configs/synthetic_agent.yaml   # :49010
    PYTHONPATH=src python -m agent.server -c configs/synthetic_cases.yaml   # no model: the cases only
    cd web && npm run build      # served at /     (or: npm run dev, :5173)

The model-call trace viewer (agent.trace_viewer) starts with it, on :49020 -
``--trace-port`` moves it, ``--trace-port 0`` leaves it off.

Work happens in background threads; every event is buffered and fanned out to
SSE subscribers, and a client that connects late (or reconnects) gets the
buffer replayed first. One agent job - a direction or a linkage - at a time.

The contract, page by page (``web/src/api.ts`` calls exactly these;
``tests/test_agent_server.py`` checks both sides agree):

1. Setup
   GET    /api/workspace                      what is loaded, sources, run defaults
   GET    /api/setup                          the editable data settings
   POST   /api/setup              {values}    apply - only if the workspace loads
   POST   /api/setup/reset                    back to the config file
   POST   /api/setup/check        {paths}     which paths exist
   GET    /api/themes                         the theme pool, each theme's runs, stale?
   GET    /api/cases                          the wiki's reviewed cases a run can be drawn from
   GET    /api/plugins                        model families, metrics, group statistics - built in
                                              and the use case's own (validation.plugins)
   POST   /api/themes                         make it again (from the task description)
   POST   /api/uploads            file, kind  keep a small file; returns its path
   POST   /api/shots/clustering   {shots, batches}   generate the clustering shots
   POST   /api/shots/categories   {name, context, ids | table, rotate, batch_size}
                                               add a shot category from the form
   POST   /api/sources            {name, schema, data}   register a source by path
   DELETE /api/sources/<name>                 forget a registered source
   GET    /api/sources/<name>/linkage         the confirmed linkage code
   POST   /api/linkage            {source}    the agent proposes a linkage
   GET    /api/linkage/<id>/stream            SSE
   POST   /api/linkage/<id>/approvals/<req>   {approved, note}
   POST   /api/linkage/<id>/cancel

2. Discover
   GET    /api/runs
   POST   /api/runs               {direction, params, replaces?, queue?}   start - or re-run,
                                               replacing an earlier run: its features leave the pool.
                                               With queue, a run with no room waits in line
   GET    /api/queue                          the runs waiting, in order
   DELETE /api/queue/<id>                     take one out of the line
                                               No direction: an open exploration, the
                                               agent drawing a theme from the pool per round
   DELETE /api/runs/<id>
   GET    /api/runs/<id>/stream               SSE
   POST   /api/runs/<id>/approvals/<req>      {approved, note}
   POST   /api/runs/<id>/cancel
   DELETE /api/runs/<id>/intents/<name>       drop one feature from the pool
   DELETE /api/runs/<id>/requests/<intent>    drop one data request from the request set
   GET    /api/runs/<id>/requests.md          a data-request run's requests, to download
   GET    /api/runs/<id>/llm_calls            every model call of a run: stage, round, tokens, time
   GET    /api/llm_calls/<n>                  one call in full: system prompt, input, output
   GET    /api/board                          the logging board: every idea, its features
                                              and requests, their checks and code, and
                                              whether each reached evaluation

3. Evaluate
   GET    /api/features                       every verified feature of every run
   GET    /api/requests                       every kept data request of every run
   GET    /api/requests.md                    all of them as one document, to download
   GET    /api/evaluations
   POST   /api/evaluations        {features: [run_id:name], combinations, together?}
                                               together: "all" | "passing" - then base + those
                                               single features in one model
   DELETE /api/evaluations/<id>
   DELETE /api/evaluations/<id>/variants/<variant>   one row off the results
   GET    /api/results                       every evaluated variant, every evaluation
   GET    /api/base_model                    the base model's card, from the latest evaluation
   DELETE /api/results                       clear them all: every finished evaluation
   GET    /api/evaluations/<id>/stream        SSE
   POST   /api/evaluations/<id>/cancel        stop it: its process, scripts and workers
   GET    /api/target_cases                   the target cases as set up: rows, cases, histories
   GET    /api/inferences                     each finished evaluation and its inference
                                              (scored when the evaluation ends)
   POST   /api/inferences         {eval_id}   score the target cases with its every model
   GET    /api/inferences/<id>                how it went, its summaries, every case's scores
   POST   /api/preliminary        {keys, bin, window, compare, seed}  (the Comparison page)
   GET    /api/segments/columns   the test data's columns to cut by
   GET    /api/segments/features  the evaluated features Segmentation can cut
   POST   /api/segments           {features, segments: [{label, conditions}]}: each feature per segment
                                              pool features on the target cases against
                                              non-cases: group statistics, curves over the
                                              days before the event, single timelines
   DELETE /api/inferences/<id>
   POST   /api/inferences/<id>/cancel
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from flask import Flask, Response, jsonify, request, send_from_directory

from agent.evaluate import (Evaluation, EvaluationProcess, base_model_card, evaluation_results, evaluation_status,
                            feature_pool, list_evaluations, removed_variants, untrained)
from agent.events import EventLog, read_events
from agent.infer import Inference, inference_result, list_inferences, preview as target_cases_preview
from agent.board import board_rows
from agent.llm_trace import store_for
from agent.memory import request_set
from agent.tools.data_pull import request_lines
from agent.execution import spark_available
from agent import themes
from agent.analyses import describe as describe_analyses
from agent.wiki import case_domain as wiki_case_domain
from agent.complexity import choices as complexity_choices
from agent.session import LEVELS, Decision, RunParams, Session, screen_metric_choices
from agent.setup import UPLOAD_LIMIT, Setup
from agent.tools.shots import categories as shot_categories, generate_clustering, write_spec

__all__ = ["create_app"]


class Cancelled(RuntimeError):
    pass


class ServerApprover:
    """A request blocks its job's thread until the user answers in the UI."""

    def __init__(self) -> None:
        self._waiting: dict[str, tuple[threading.Event, list[Decision]]] = {}
        self.cancelled = threading.Event()

    def request(self, kind: str, payload: dict[str, Any]) -> Decision:
        done, answer = threading.Event(), []
        self._waiting[payload["req_id"]] = (done, answer)
        while not done.wait(0.5):
            if self.cancelled.is_set():
                raise Cancelled("the run was stopped while waiting for approval")
        return answer[0]

    def resolve(self, req_id: str, decision: Decision) -> bool:
        entry = self._waiting.pop(req_id, None)
        if entry is None:
            return False
        entry[1].append(decision)
        entry[0].set()
        return True


class Hub:
    """One job's events, their subscribers, and the worker thread."""

    def __init__(self, job: Any, approver: ServerApprover | None = None):
        self.job = job
        self.approver = approver or ServerApprover()
        self.subscribers: list[queue.Queue] = []
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        job.listeners.append(self.publish)

    def publish(self, record: dict[str, Any]) -> None:
        with self.lock:
            for q in list(self.subscribers):
                q.put(record)

    def start(self, work: Callable[[], Any]) -> None:
        def wrapped() -> None:
            try:
                work()
            except Exception:  # noqa: BLE001 - already recorded as an error event
                pass

        self.thread = threading.Thread(target=wrapped, daemon=True)
        self.thread.start()

    @property
    def busy(self) -> bool:
        # An evaluation is done once its log ends, though its process may still exit.
        return self.thread is not None and self.thread.is_alive() \
            and not getattr(self.job, "done", False)

    def stream(self) -> Response:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.subscribers.append(q)
            replay = list(self.job.events)

        def generate():
            try:
                last = 0
                for record in replay:
                    last = record["seq"]
                    yield _frame(record)
                while True:
                    try:
                        record = q.get(timeout=5)
                    except queue.Empty:
                        yield "event: ping\ndata: {}\n\n"
                        continue
                    if record["seq"] > last:
                        yield _frame(record)
            finally:
                with self.lock:
                    if q in self.subscribers:
                        self.subscribers.remove(q)

        return Response(generate(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class StartError(Exception):
    """A run that cannot start, and the HTTP status that says why."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


QUEUE_POLL_S = 2.0                             # how often the queue looks for room


def _frame(record: dict[str, Any]) -> str:
    return f"event: {record['event']}\ndata: {json.dumps(record, default=str)}\n\n"


def shot_summaries(ws: Any) -> list[dict[str, Any]]:
    """The shot categories for the Setup page; a spec that will not load says why."""
    try:
        return [c.summary(ws.target) for c in shot_categories(ws)]
    except Exception as error:  # noqa: BLE001 - shown on the page, not fatal
        return [{"key": "error", "name": "Shots could not load", "context": str(error),
                 "kind": "error", "rotate": False, "batch_size": None, "batches": 0,
                 "per_batch": [], "path": None, "ids": 0, "found": 0, "columns": 0,
                 "classes": {}, "missing": [], "n_missing": 0}]


def _run_summary(folder: Path) -> dict[str, Any] | None:
    events = read_events(folder / "events.jsonl")
    started = next((e for e in events if e["event"] == "run_started"), None)
    if started is None:
        return None
    done = next((e for e in reversed(events) if e["event"] == "run_done"), None)
    ledger = folder / "ledger.json"
    entries = json.loads(ledger.read_text()) if ledger.exists() else []
    requests = folder / "data_requests.json"
    n_requests = sum(1 for r in json.loads(requests.read_text()) if not r.get("deleted")) \
        if requests.exists() else 0
    levels = (started.get("params") or {}).get("levels") or []
    return {"run_id": folder.name, "direction": started["direction"], "K": started["K"],
            "explore": bool(started.get("explore")),
            "mode": "l3" if levels == ["L3"] else "features", "requests": n_requests,
            "started": started["ts"], "params": started.get("params"),
            "verified": sum(1 for e in entries if e.get("verified") and not e.get("deleted")),
            "status": "done" if done else "unfinished",
            "stopped_because": done["stopped_because"] if done else None}


def create_app(config_path: str, static_dir: str | None = None,
               run_session: Callable[[Session], Any] | None = None,
               make_themes: Callable[[Any], list[str]] | None = None,
               ingest_wiki: Callable[[Any], Any] | None = None,
               write_experiments: Callable[[Any, str, Any], Any] | None = None) -> Flask:
    """``run_session`` runs an agent job, ``make_themes`` the theme pool,
    ``ingest_wiki`` the wiki's raw files (agent.wiki_ingest) and ``write_experiments``
    the wiki's experiment pages - ``(ws, "run", folder)`` when a discovery run ends,
    ``(ws, "evaluation", eval_id)`` when an evaluation does (agent.experiments). The
    defaults drive the LLM. Tests pass their own, so the whole API can be exercised
    without a model; with their own ``run_session`` and no ``write_experiments``, no
    experiment page is written."""
    setup = Setup(config_path)
    cfg, ws = setup.load()
    ctx: dict[str, Any] = {"cfg": cfg, "ws": ws}
    starting = threading.Lock()                # a run counted and started as one step
    hubs: dict[str, dict[str, Hub]] = {"direction": {}, "linkage": {}, "evaluation": {},
                                       "inference": {}}
    app = Flask(__name__, static_folder=None)
    app.config["WORKSPACE"] = ctx              # the loaded config, for start_trace_viewer
    # Uploads are for small files; refuse anything bigger before reading it.
    app.config["MAX_CONTENT_LENGTH"] = UPLOAD_LIMIT + 2**20

    def _default_runner(session: Session) -> Any:
        from agent.agent import run_direction

        return run_direction(session)

    runner = run_session or _default_runner
    theme_maker = make_themes or themes.generate
    ctx["themes"] = {"generating": False, "error": None}

    def refresh_themes(force: bool = False) -> None:
        """Make the theme pool in the background - when the task is described and
        the pool is missing or made for another task, or when asked."""
        state, ws = ctx["themes"], ctx["ws"]
        if state["generating"]:
            return
        now = themes.pool(ws)
        if not now["ready"] or not (force or now["stale"] or not now["examples"]):
            return
        state.update(generating=True, error=None)

        def work() -> None:
            try:
                theme_maker(ws)
            except Exception as exc:  # noqa: BLE001 - shown where the pool is
                state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                state["generating"] = False

        threading.Thread(target=work, daemon=True).start()

    def _default_ingest(cfg: Any) -> Any:
        from agent.wiki_ingest import ingest

        return ingest(cfg)

    wiki_ingest = ingest_wiki or _default_ingest
    ctx["wiki"] = {"ingesting": False, "error": None}

    def refresh_wiki() -> None:
        """Ingest the wiki's new raw files in the background, when there are any."""
        from agent.wiki_ingest import pending

        state = ctx["wiki"]
        if state["ingesting"] or not pending():
            return
        state.update(ingesting=True, error=None)

        def work() -> None:
            try:
                wiki_ingest(ctx["cfg"])
            except Exception as exc:  # noqa: BLE001 - kept for the status
                state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                state["ingesting"] = False

        threading.Thread(target=work, daemon=True).start()

    def _default_experiments(ws: Any, kind: str, what: Any) -> Any:
        from agent import experiments

        return (experiments.after_run(ws, what) if kind == "run"
                else experiments.after_evaluation(ws, what))

    experiments_writer = write_experiments or (None if run_session else _default_experiments)
    ctx["experiments"] = {"writing": 0, "error": None}

    def write_experiment(kind: str, what: Any) -> None:
        """An experiment page written or revised in the background - after a run, after
        an evaluation."""
        if experiments_writer is None:
            return
        state = ctx["experiments"]
        state["writing"] += 1

        def work() -> None:
            try:
                experiments_writer(ctx["ws"], kind, what)
            except Exception as exc:  # noqa: BLE001 - kept for the status
                state["error"] = f"{kind} {what}: {type(exc).__name__}: {exc}"
            finally:
                state["writing"] -= 1

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ helpers
    def busy_jobs(kind: str | None = None) -> list[str]:
        """The agent jobs running now: a discovery run or a linkage."""
        return [job for k in ("direction", "linkage") if kind in (None, k)
                for job, hub in list(hubs[k].items()) if hub.busy]

    def busy_job() -> str | None:
        jobs = busy_jobs()
        return jobs[0] if jobs else None

    def job_hub(kind: str, job_id: str) -> Hub:
        if job_id not in hubs[kind]:
            if kind in ("evaluation", "inference"):
                # A past evaluation is only replayed, so its log is enough -
                # and it stays viewable after the runs it drew on are deleted.
                folder = Path(ctx["cfg"].agent.run_dir) / f"{kind}s" / job_id
                if not (folder / "events.jsonl").exists():
                    raise FileNotFoundError(f"no {kind} {job_id}")
                job: Any = EventLog(folder, job_id)
            else:
                job = Session.resume(ctx["ws"], job_id, kind=kind)
            hubs[kind][job_id] = Hub(job)
        return hubs[kind][job_id]

    def source_states() -> list[dict[str, Any]]:
        w = ctx["ws"]
        linked, registered = set(w.linked()), w.registered()
        return [{**s.summary(), "registered": s.name in registered,
                 "state": ("linked" if s.name in linked else
                           "needs_linkage" if s.usable else "schema_only")}
                for s in w.sources().values()]

    def start_session(session: Session, approver: ServerApprover) -> Hub:
        hub = Hub(session, approver)
        hubs[session.kind][session.run_id] = hub

        def work() -> None:
            try:
                runner(session)
            finally:                          # what the run taught, in the wiki
                if session.kind == "direction":
                    write_experiment("run", session.run_dir)

        hub.start(work)
        return hub

    def watch_sources() -> None:
        seen: dict[str, bool] = {}
        while True:
            time.sleep(3)
            try:
                now = ctx["ws"].sources()
            except Exception:  # noqa: BLE001 - a half-written file; try again
                continue
            for name, src in now.items():
                if seen and seen.get(name) != src.usable:
                    for run in busy_jobs("direction"):
                        hubs["direction"][run].job.emit("source_detected", **src.summary())
            seen = {n: s.usable for n, s in now.items()}

    threading.Thread(target=watch_sources, daemon=True).start()
    refresh_themes()                           # missing, or made for another task
    refresh_wiki()                             # raw files added while the server was down

    def error(message: str, status: int = 400):
        return jsonify(error=message), status

    # ------------------------------------------------------------- 1. setup
    @app.get("/api/workspace")
    def get_workspace():
        c, w = ctx["cfg"], ctx["ws"]
        agent = c.agent
        scope = w.scope()
        return jsonify({
            "name": c.run.name, "base_features": len(w.base_features),
            # the mode (agent.modes): with the model data, or the cases only - what differs
            "mode": w.mode.describe(),
            # where a run's case ids may come from (agent.wiki.case_domain)
            "case_domain": wiki_case_domain(c),
            "id_column": w.id_col, "id_format": c.data.id_format, "target": w.target,
            "screen_rows": {"fit": w.n_screen_train, "scored": len(w.screen) - w.n_screen_train},
            "additional_data_dir": c.discovery.additional_data.dir,
            "sources": source_states(),
            "scope": scope["status"].value_counts().to_dict() if len(scope) else {},
            "scopes": {name: (scope[scope["scope"] == name]["status"].value_counts().to_dict()
                              if len(scope) else {}) for name in w.scopes},
            "scope_files": [{"scope": n, "name": p.name, "path": str(p)} for n, p in w.scope_files()],
            "scope_notes": [{"name": n, "chars": len(t)} for n, t in w.scope_notes()],
            "shots": shot_summaries(w),
            "defaults": {"K": agent.max_intents, "model": agent.llm.model,
                         "ideas_per_round": agent.ideas_per_round,
                         "engine": agent.engine, "min_gini_gain": agent.min_gini_gain,
                         "min_capture_gain": agent.min_capture_gain,
                         "capture_percent": c.discovery.capture_percent,
                         "screen_metrics": RunParams(levels=["L1"]).resolve(w).screen_metrics,
                         "max_complexity": agent.max_complexity or "complex",
                         "levels": list(LEVELS), "level_weights": list(agent.level_weights)},
            # The pages under Evaluate this use case runs (agent.analyses).
            "analyses": describe_analyses(c),
            "choices": {"models": list(dict.fromkeys([agent.llm.model, *agent.models])),
                        "engines": ["pandas", *(["spark"] if spark_available() else []), "sql"], "levels": list(LEVELS),
                        "screen_metrics": screen_metric_choices(w),
                        "complexity": complexity_choices()},
            "active_run": next(iter(busy_jobs("direction")), None),
            "queued_runs": sum(1 for e in read_queue() if not e["error"]),
            "active_linkage": next(iter(busy_jobs("linkage")), None),
            # The trace viewer started beside this server, if any (start_trace_viewer).
            "trace_viewer": app.config.get("TRACE_VIEWER"),
        })

    @app.get("/api/setup")
    def get_setup():
        return jsonify(setup.view(ctx["cfg"]))

    @app.post("/api/setup")
    def apply_setup():
        if busy_job():
            return error("an agent job is running; change the data when it is done", 409)
        try:
            ctx["cfg"], ctx["ws"] = setup.apply(request.get_json(force=True).get("values") or {})
        except Exception as exc:  # noqa: BLE001 - every reason goes back to the form
            return error(f"{type(exc).__name__}: {exc}")
        refresh_themes()                       # a new task description, a new pool
        return jsonify(setup.view(ctx["cfg"]))

    @app.get("/api/themes")
    def get_themes():
        return jsonify({**themes.pool(ctx["ws"]), **ctx["themes"]})

    @app.get("/api/plugins")
    def get_plugins():
        from validation import plugins
        from validation.config import PROJECT_ROOT
        from validation.stages.analysis import extra_metrics

        cfg = ctx["cfg"]
        plugins.load(cfg.plugins, PROJECT_ROOT)            # again if the file changed
        return jsonify({**plugins.describe(), "family": cfg.model.family,
                        "measured": extra_metrics(cfg), "plugin_files": list(cfg.plugins)})

    @app.get("/api/cases")
    def get_cases():
        # Only the cases a run may draw from: those of the use case's subdomain (case_domain).
        from agent import wiki

        area = wiki.case_domain(ctx["cfg"])
        return jsonify(themes.case_list(area) if area else [])

    @app.post("/api/themes")
    def make_themes_now():
        if ctx["themes"]["generating"]:
            return error("the themes are being made", 409)
        if not themes.pool(ctx["ws"])["ready"]:
            return error("describe the task in Setup first: the themes are drawn from it")
        refresh_themes(force=True)
        return jsonify({**themes.pool(ctx["ws"]), **ctx["themes"]}), 202

    @app.post("/api/shots/clustering")
    def make_clustering_shots():
        """Pick the clustering shots from the screen's fit rows and point the setup at them."""
        if busy_job():
            return error("an agent job is running; change the data when it is done", 409)
        body = request.get_json(force=True)
        try:
            path = generate_clustering(ctx["ws"], shots=int(body.get("shots") or 32),
                                       batches=int(body.get("batches") or 4))
            ctx["cfg"], ctx["ws"] = setup.apply({"discovery.few_shot_path": str(path)})
        except Exception as exc:  # noqa: BLE001 - every reason goes back to the form
            return error(f"{type(exc).__name__}: {exc}")
        return jsonify(path=str(path), shots=shot_summaries(ctx["ws"]))

    @app.post("/api/shots/categories")
    def add_shot_category():
        """Write a category's spec from the form and append it to the shot list."""
        if busy_job():
            return error("an agent job is running; change the data when it is done", 409)
        body = request.get_json(force=True)
        raw_ids = body.get("ids") or []
        ids = raw_ids if isinstance(raw_ids, list) else re.split(r"[\s,;]+", str(raw_ids))
        try:
            path = write_spec(setup.root / "uploads" / "shot_spec",
                              str(body.get("name") or ""), str(body.get("context") or ""),
                              ids=[i for i in ids if i.strip()] or None,
                              table=str(body.get("table") or "").strip() or None,
                              rotate=bool(body.get("rotate")),
                              batch_size=int(body.get("batch_size") or 0) or None)
            current = list(ctx["cfg"].discovery.shot_spec_paths)
            ctx["cfg"], ctx["ws"] = setup.apply(
                {"discovery.shot_spec_paths": [*[p for p in current if p != str(path)], str(path)]})
        except Exception as exc:  # noqa: BLE001 - every reason goes back to the form
            return error(f"{type(exc).__name__}: {exc}")
        return jsonify(path=str(path), shots=shot_summaries(ctx["ws"]))

    @app.post("/api/setup/reset")
    def reset_setup():
        if busy_job():
            return error("an agent job is running", 409)
        ctx["cfg"], ctx["ws"] = setup.reset()
        return jsonify(setup.view(ctx["cfg"]))

    @app.post("/api/setup/check")
    def check_paths():
        return jsonify(setup.check(list(request.get_json(force=True).get("paths") or [])))

    @app.post("/api/uploads")
    def upload():
        file = request.files.get("file")
        if file is None:
            return error("send the file as multipart field 'file'")
        try:
            return jsonify(setup.save_upload(request.form.get("kind", ""), file.filename or "",
                                             file.read()))
        except (ValueError, KeyError, zipfile.BadZipFile) as exc:
            return error(str(exc))

    @app.post("/api/sources")
    def register_source():
        body = request.get_json(force=True)
        try:
            ctx["ws"].register_source(str(body.get("name") or "").strip(),
                                      str(body.get("schema") or "").strip(),
                                      str(body.get("data") or "").strip() or None)
        except ValueError as exc:
            return error(str(exc))
        return jsonify(sources=source_states())

    @app.delete("/api/sources/<name>")
    def unregister_source(name: str):
        if not ctx["ws"].unregister_source(name):
            return error(f"{name} is not a registered source (files in the folder are "
                         "removed by deleting them)", 404)
        return jsonify(sources=source_states())

    @app.get("/api/sources/<name>/linkage")
    def source_linkage(name: str):
        code = ctx["ws"].linkage_code(name)
        return jsonify(code=code) if code is not None else error("no confirmed linkage", 404)

    @app.post("/api/linkage")
    def start_linkage():
        body = request.get_json(force=True)
        source = str(body.get("source") or "")
        src = ctx["ws"].sources().get(source)
        if src is None or not src.usable:
            return error(f"{source!r} is not a source with data")
        if busy_job():
            return error(f"{busy_job()} is still running", 409)
        approver = ServerApprover()
        session = Session(ctx["ws"], f"Link {source}", approver=approver, kind="linkage",
                          source=source,
                          params=RunParams(model=body.get("model"), engine=body.get("engine"),
                                           sources=[source]))
        start_session(session, approver)
        return jsonify(run_id=session.run_id), 202

    # ---------------------------------------------- shared job endpoints
    def job_routes(prefix: str, kind: str) -> None:
        @app.get(f"/api/{prefix}/<job_id>/stream", endpoint=f"{kind}_stream")
        def stream(job_id: str):
            try:
                return job_hub(kind, job_id).stream()
            except FileNotFoundError as exc:
                return error(str(exc), 404)

        if kind in ("evaluation", "inference"):
            return

        @app.post(f"/api/{prefix}/<job_id>/approvals/<req_id>", endpoint=f"{kind}_approve")
        def approve(job_id: str, req_id: str):
            body = request.get_json(force=True)
            ok = job_hub(kind, job_id).approver.resolve(
                req_id, Decision(bool(body.get("approved")), str(body.get("note") or "")))
            return jsonify(ok=True) if ok else error("no such pending request", 404)

        @app.post(f"/api/{prefix}/<job_id>/cancel", endpoint=f"{kind}_cancel")
        def cancel(job_id: str):
            hub = job_hub(kind, job_id)
            hub.approver.cancelled.set()
            hub.job.cancelled = True
                       # No thread is left to see the flag - the server stopped under the run - so
           # end it here, or its log never ends and the page shows it running forever.
            if not hub.busy and not hub.job.finished:
               hub.job.end("", stopped_because="stopped by the user - it was no longer "
                                                "running (the server had stopped under it)")
            return jsonify(ok=True)

    job_routes("linkage", "linkage")
    job_routes("runs", "direction")
    job_routes("evaluations", "evaluation")

    # ---------------------------------------------------------- 2. discover
    @app.get("/api/runs")
    def list_runs():
        root = Path(ctx["cfg"].agent.run_dir)
        folders = [d for d in sorted(root.glob("*"), reverse=True)
                   if d.is_dir() and d.name not in ("evaluations", "inferences", "linkage", "replaced")] \
            if root.exists() else []
        out = [r for r in (_run_summary(d) for d in folders) if r]
        for r in out:
            if r["run_id"] in hubs["direction"] and hubs["direction"][r["run_id"]].busy:
                r["status"] = "running"
        return jsonify(out)

    @app.post("/api/runs")
    def start_run():
        refresh_wiki()                         # raw files added since
        body = request.get_json(force=True)
        direction = (body.get("direction") or "").strip()
        cases = [str(c).strip() for c in (body.get("params") or {}).get("cases") or [] if str(c).strip()]
        area = str((body.get("params") or {}).get("case_area") or "").strip().strip("/")
        explore = not direction or bool(cases) or bool(area)
        if area:
            # Drawn from every reviewed case of the use case's subdomain.
            from agent.session import area_cases

            try:
                area, _ = area_cases(ctx["ws"], area)
            except ValueError as exc:
                return error(str(exc))
            direction = f"Cases of {area}" + (f" - {direction}" if direction else "")
        elif cases:
            # Drawn from chosen cases: their patterns are its themes; the analyst's
            # words, if any, ride along.
            try:
                from agent import wiki

                chosen = wiki.chosen_cases(cases, area=wiki.case_domain(ctx["cfg"]))
            except ValueError as exc:
                return error(str(exc))
            direction = "Cases: " + ", ".join(p.case_id for p in chosen) + (f" - {direction}" if direction else "")
        elif explore:
            # No direction: an open exploration - the agent draws its themes.
            if not themes.pool(ctx["ws"])["themes"]:
                return error("no direction given and nothing to explore yet - write one, or "
                             + ("make the themes in Setup (they are drawn from the task)"
                                if ctx["ws"].mode.screened else
                                "add reviewed cases with patterns to the wiki's "
                                f"{wiki_case_domain(ctx['cfg']) or 'subdomain (agent.wiki.case_domain)'}"))
            direction = themes.OPEN
        with starting:
            blocked = start_blocked()
            waiting = any(not e["error"] for e in read_queue())
            if (blocked or waiting) and body.get("queue"):
                # Waits in line - behind any already waiting; the dispatcher
                # starts it when there is room.
                try:
                    RunParams(**{k: (body.get("params") or {}).get(k)
                                 for k in RunParams.__dataclass_fields__})
                except (TypeError, ValueError) as exc:
                    return error(str(exc))
                entry = {"queue_id": f"q{time.time_ns()}", "direction": direction,
                         "explore": explore, "params": body.get("params") or {},
                         "replaces": str(body.get("replaces") or "").strip() or None,
                         "queued": time.time(), "error": None}
                queue_now = read_queue() + [entry]
                write_queue(queue_now)
                return jsonify(queued=entry["queue_id"],
                               position=sum(1 for q in queue_now if not q["error"])), 202
            if blocked:
                return error(blocked, 409)
            try:
                run_id, replaced = launch(body, direction, explore)
            except StartError as exc:
                return error(str(exc), exc.status)
        return jsonify(run_id=run_id, replaced=replaced), 202

    def start_blocked() -> str | None:
        """Why a discovery run cannot start now, or None: one agent job at a time."""
        job = busy_job()
        return f"{job} is still running" if job else None

    def launch(body: dict[str, Any], direction: str, explore: bool) -> tuple[str, str | None]:
        """Start a discovery run now - the caller has checked there is room."""
        raw = body.get("params") or {}
        replaces = str(body.get("replaces") or "").strip()
        old = Session.folder_for(ctx["ws"], replaces) if replaces else None
        if old is not None:
            if replaces in hubs["direction"] and hubs["direction"][replaces].busy:
                raise StartError(f"{replaces} is still running; stop it before re-running", 409)
            if not (old / "events.jsonl").exists():
                raise StartError(f"no run {replaces} to replace", 404)
        try:
            params = RunParams(**{k: raw.get(k) for k in RunParams.__dataclass_fields__})
            approver = ServerApprover()
            session = Session(ctx["ws"], direction, approver=approver, params=params,
                              explore=explore)
        except (TypeError, ValueError) as exc:
            raise StartError(str(exc)) from exc
        if old is not None:
            # Replaced, not deleted: out of the list and the pool, kept on disk.
            archive = Path(ctx["cfg"].agent.run_dir) / "replaced"
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(archive / replaces))
            hubs["direction"].pop(replaces, None)
            session.emit("run_replaces", replaces=replaces)
        start_session(session, approver)
        return session.run_id, replaces or None

    # The queue: runs asked for while there was no room, started in order as
    # runs end. Kept on disk, so a restarted server picks it up.
    def queue_path() -> Path:
        return Path(ctx["cfg"].agent.run_dir) / "queue.json"

    def read_queue() -> list[dict[str, Any]]:
        path = queue_path()
        try:
            return json.loads(path.read_text()) if path.exists() else []
        except ValueError:
            return []

    def write_queue(entries: list[dict[str, Any]]) -> None:
        path = queue_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, indent=1))

    def dispatch() -> None:
        """Start the queue's next run whenever there is room - one per pass, so a
        run counts as running before the next is weighed."""
        with starting:
            entries = read_queue()
            nxt = next((e for e in entries if not e["error"]), None)
            if nxt is None or start_blocked():
                return
            try:
                launch(nxt, nxt["direction"], nxt["explore"])
                entries.remove(nxt)
            except Exception as exc:  # noqa: BLE001 - kept in line, marked, for the user
                nxt["error"] = str(exc)
            write_queue(entries)

    def dispatcher() -> None:
        while True:
            time.sleep(QUEUE_POLL_S)
            try:
                dispatch()
            except Exception:  # noqa: BLE001 - try again on the next pass
                continue

    threading.Thread(target=dispatcher, daemon=True).start()

    @app.get("/api/queue")
    def get_queue():
        return jsonify(read_queue())

    @app.delete("/api/queue/<queue_id>")
    def unqueue(queue_id: str):
        with starting:
            entries = read_queue()
            kept = [e for e in entries if e["queue_id"] != queue_id]
            if len(kept) == len(entries):
                return error(f"{queue_id} is not in the queue", 404)
            write_queue(kept)
        return jsonify(ok=True)

    @app.delete("/api/runs/<run_id>")
    def delete_run(run_id: str):
        hub = hubs["direction"].get(run_id)
        if hub and hub.busy:
            return error("stop the run before deleting it", 409)
        folder = Session.folder_for(ctx["ws"], run_id)
        if not (folder / "events.jsonl").exists():
            return error(f"no run {run_id}", 404)
        shutil.rmtree(folder)
        hubs["direction"].pop(run_id, None)
        if (store := store_for(ctx["cfg"])):
            store.delete_run(run_id)                 # its model calls go with it
        return jsonify(ok=True)

    @app.get("/api/runs/<run_id>/llm_calls")
    def llm_calls(run_id: str):
        store = store_for(ctx["cfg"])
        return jsonify(store.calls(run_id) if store else [])

    @app.get("/api/llm_calls/<int:call_id>")
    def llm_call(call_id: int):
        store = store_for(ctx["cfg"])
        found = store.call(call_id) if store else None
        return jsonify(found) if found else error(f"no model call {call_id}", 404)

    @app.get("/api/runs/<run_id>/requests.md")
    def requests_report(run_id: str):
        path = Session.folder_for(ctx["ws"], run_id) / "data_requests.md"
        if not path.exists():
            return error("this run has no data requests", 404)
        return Response(path.read_text(), mimetype="text/markdown", headers={
            "Content-Disposition": f'attachment; filename="data_requests_{run_id}.md"'})

    @app.delete("/api/runs/<run_id>/intents/<name>")
    def delete_intent(run_id: str, name: str):
        hub = job_hub("direction", run_id)
        if hub.busy:
            return error("the run is still going; delete intents when it is done", 409)
        if not hub.job.delete_intent(name):
            return error(f"no intent {name} in {run_id}", 404)
        return jsonify(ok=True)

    @app.delete("/api/runs/<run_id>/requests/<intent>")
    def delete_request(run_id: str, intent: str):
        hub = job_hub("direction", run_id)
        if hub.busy:
            return error("the run is still going; remove requests when it is done", 409)
        if not hub.job.delete_request(intent):
            return error(f"no request {intent} in {run_id}", 404)
        return jsonify(ok=True)

    @app.get("/api/board")
    def board():
        return jsonify(board_rows(ctx["ws"]))

    # ---------------------------------------------------------- 3. evaluate
    @app.get("/api/features")
    def features():
        status = evaluation_status(ctx["ws"])
        return jsonify([{**f, "evaluation": status.get(f["key"])} for f in feature_pool(ctx["ws"])])

    @app.get("/api/requests")
    def requests_set():
        return jsonify(request_set(ctx["ws"]))

    @app.get("/api/requests.md")
    def requests_set_report():
        items = request_set(ctx["ws"])
        lines = ["# Data requests", "",
                 f"{len(items)} kept across {len({r['run_id'] for r in items})} runs", ""]
        for run_id in dict.fromkeys(r["run_id"] for r in items):
            group = [r for r in items if r["run_id"] == run_id]
            lines += [f"# {group[0]['direction']}", "", f"Run `{run_id}`", ""]
            for r in group:
                lines += request_lines(r)
        return Response("\n".join(lines), mimetype="text/markdown", headers={
            "Content-Disposition": 'attachment; filename="data_requests.md"'})

    @app.get("/api/evaluations")
    def evaluations():
        out = list_evaluations(ctx["ws"])
        for e in out:
            if e["eval_id"] in hubs["evaluation"] and hubs["evaluation"][e["eval_id"]].busy:
                e["status"] = "running"
        return jsonify(out)

    @app.get("/api/results")
    def results():
        return jsonify(evaluation_results(ctx["ws"]))

    @app.get("/api/base_model")
    def base_model():
        return jsonify(base_model_card(ctx["ws"]))

    @app.delete("/api/results")
    def clear_results():
        """Clear the results: delete every finished evaluation. A running one stays."""
        cleared = []
        for e in list_evaluations(ctx["ws"]):
            hub = hubs["evaluation"].get(e["eval_id"])
            if e["status"] == "running" or (hub and hub.busy):
                continue
            shutil.rmtree(Path(ctx["cfg"].agent.run_dir) / "evaluations" / e["eval_id"])
            hubs["evaluation"].pop(e["eval_id"], None)
            cleared.append(e["eval_id"])
        return jsonify(ok=True, cleared=cleared)

    @app.post("/api/evaluations")
    def start_evaluation():
        body = request.get_json(force=True)
        try:
            job = Evaluation(ctx["ws"], list(body.get("features") or []),
                             dict(body.get("combinations") or {}),
                             together=body.get("together") or None)
        except (KeyError, ValueError) as exc:
            return error(str(exc))
        process = EvaluationProcess(job)
        hub = Hub(process)
        hubs["evaluation"][job.eval_id] = hub

        def work() -> None:
            process.run()                     # the evaluation, then its inference
            write_experiment("evaluation", job.eval_id)

        hub.start(work)
        return jsonify(eval_id=job.eval_id), 202

    @app.post("/api/evaluations/<eval_id>/cancel")
    def cancel_evaluation(eval_id: str):
        hub = hubs["evaluation"].get(eval_id)
        if hub is None or not hub.busy or not isinstance(hub.job, EvaluationProcess):
            return error(f"{eval_id} is not running", 409)
        hub.job.stop()
        return jsonify(ok=True)

    @app.delete("/api/evaluations/<eval_id>")
    def delete_evaluation(eval_id: str):
        hub = hubs["evaluation"].get(eval_id)
        if hub and hub.busy:
            return error("the evaluation is still running", 409)
        folder = Path(ctx["cfg"].agent.run_dir) / "evaluations" / eval_id
        if not folder.exists():
            return error(f"no evaluation {eval_id}", 404)
        shutil.rmtree(folder)
        hubs["evaluation"].pop(eval_id, None)
        return jsonify(ok=True)

    @app.delete("/api/evaluations/<eval_id>/variants/<variant>")
    def remove_variant(eval_id: str, variant: str):
        """Take one variant off the results. Its record stays in the evaluation's log;
        once every variant is off, the evaluation itself is deleted."""
        try:
            hub = job_hub("evaluation", eval_id)
        except FileNotFoundError:
            return error(f"no evaluation {eval_id}", 404)
        if hub.busy:
            return error("the evaluation is still running", 409)
        events = hub.job.events
        done = next((e for e in reversed(events) if e["event"] == "eval_done"), None)
        summary = next((e for e in list_evaluations(ctx["ws"]) if e["eval_id"] == eval_id), None)
        trained = {r["variant"] for r in (done or {}).get("comparison", [])}
        variants = (trained | ({r["variant"] for r in untrained(summary, done, trained)}
                               if done and summary else set())) - {"base"}
        removed = removed_variants(events)
        if variant not in variants or variant in removed:
            return error(f"no result {variant} in {eval_id}", 404)
        if variants <= removed | {variant}:
            shutil.rmtree(Path(ctx["cfg"].agent.run_dir) / "evaluations" / eval_id)
            hubs["evaluation"].pop(eval_id, None)
            return jsonify(ok=True, evaluation_deleted=True)
        hub.job.emit("variant_removed", variant=variant)
        return jsonify(ok=True, evaluation_deleted=False)

    # --------------------------------------------------------- 3. inference
    @app.get("/api/target_cases")
    def target_cases():
        return jsonify(target_cases_preview(ctx["ws"]))

    def inferring(eval_id: str) -> bool:
        """Its inference runs: its log has not ended, and the thread that writes it -
        started here, or the evaluation's own process - is alive."""
        events = read_events(Path(ctx["cfg"].agent.run_dir) / "inferences" / eval_id / "events.jsonl")
        if not events or any(e["event"] in ("infer_done", "infer_error", "infer_stopped")
                             for e in events):
            return False
        return any(eval_id in hubs[k] and hubs[k][eval_id].thread is not None
                   and hubs[k][eval_id].thread.is_alive() for k in ("inference", "evaluation"))

    @app.get("/api/inferences")
    def inferences():
        out = list_inferences(ctx["ws"])
        for e in out:
            if e["status"] == "running" and not inferring(e["eval_id"]):
                e["status"] = "stopped"         # a server restart ended it
        return jsonify(out)

    @app.post("/api/inferences")
    def start_inference():
        eval_id = str(request.get_json(force=True).get("eval_id") or "")
        if inferring(eval_id):
            return error("its target cases are being scored already", 409)
        try:
            job = Inference(ctx["ws"], eval_id)
        except (KeyError, ValueError) as exc:
            return error(str(exc))
        hub = Hub(job)
        hubs["inference"][job.infer_id] = hub
        hub.start(job.run)
        return jsonify(infer_id=job.infer_id), 202

    @app.get("/api/inferences/<infer_id>")
    def get_inference(infer_id: str):
        try:
            return jsonify(inference_result(ctx["ws"], infer_id))
        except FileNotFoundError as exc:
            return error(str(exc), 404)

    @app.get("/api/segments/columns")
    def get_segment_columns():
        from agent.segments import segment_columns

        return jsonify(segment_columns(ctx["ws"]))

    @app.get("/api/segments/features")
    def get_segment_features():
        from agent.segments import segment_features

        return jsonify(segment_features(ctx["ws"]))

    @app.post("/api/segments")
    def post_segments():
        from agent.segments import segments

        body = request.get_json(force=True) or {}
        try:
            defs = [{"label": str(d.get("label") or ""), "conditions": list(d.get("conditions") or [])}
                    for d in body.get("segments") or []]
            return jsonify(segments(ctx["ws"], [str(p) for p in body.get("features") or []], defs))
        except (ValueError, KeyError) as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/api/preliminary")
    def post_preliminary():
        from agent.preliminary import preliminary

        body = request.get_json(force=True) or {}
        try:
            return jsonify(preliminary(ctx["ws"], list(body.get("keys") or []),
                                       bin_days=max(1, int(body.get("bin") or 30)),
                                       window=max(1, int(body.get("window") or 365)),
                                       compare=(None if body.get("compare") is None
                                                else [str(c) for c in body["compare"]]),
                                       seed=int(body.get("seed") or 0)))
        except ValueError as exc:
            return error(str(exc))

    @app.post("/api/inferences/<infer_id>/cancel")
    def cancel_inference(infer_id: str):
        hub = hubs["inference"].get(infer_id)
        if hub is None or not hub.busy:
            return error(f"{infer_id} is not running", 409)
        hub.job.cancelled = True
        return jsonify(ok=True)

    @app.delete("/api/inferences/<infer_id>")
    def delete_inference(infer_id: str):
        if inferring(infer_id):
            return error("the inference is still running", 409)
        folder = Path(ctx["cfg"].agent.run_dir) / "inferences" / infer_id
        if not folder.exists():
            return error(f"no inference {infer_id}", 404)
        shutil.rmtree(folder)
        hubs["inference"].pop(infer_id, None)
        return jsonify(ok=True)

    # ------------------------------------------------------- built frontend
    static_dir = str(Path(static_dir).resolve()) if static_dir else None
    if static_dir and Path(static_dir).exists():
        @app.get("/")
        @app.get("/<path:path>")
        def frontend(path: str = "index.html"):
            target = Path(static_dir) / path
            name = path if target.is_file() else "index.html"
            response = send_from_directory(static_dir, name)
            if name == "index.html":
                # Assets are content-hashed; the page that names them must not
                # be cached, or a rebuild keeps serving the old bundle.
                response.headers["Cache-Control"] = "no-cache"
            return response

    return app


def start_trace_viewer(app: Flask, host: str, port: int) -> str | None:
    """Serve the model-call trace viewer (agent.trace_viewer) beside the app, on its
    own port, in a daemon thread - it ends with the server. Its address goes to the
    app (GET /api/workspace) so the UI can link to it. None when it cannot start:
    the server runs on without it."""
    from werkzeug.serving import make_server

    from agent.llm_trace import trace_path
    from agent.trace_viewer import create_viewer

    cfg = app.config["WORKSPACE"]["cfg"]
    try:
        from agent.wiki import WIKI_DIR

        server = make_server(host, port, create_viewer(trace_path(cfg), cfg.agent.run_dir,
                                                       WIKI_DIR, cfg), threaded=True)
    except (OSError, SystemExit) as err:         # the port is taken: werkzeug exits on it
        print(f"trace viewer not started on port {port}: {err or 'address in use'}")
        return None
    threading.Thread(target=server.serve_forever, name="trace-viewer", daemon=True).start()
    url = f"http://{host}:{server.server_port}"
    app.config["TRACE_VIEWER"] = url
    print(f"trace viewer on {url}")
    return url


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--port", type=int, default=49010)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--static", default="web/dist")
    parser.add_argument("--trace-port", type=int, default=49020,
                        help="the model-call trace viewer's port; 0 = do not start it")
    args = parser.parse_args(argv)
    from agent import at_project_root

    config = at_project_root(args.config)
    app = create_app(config, args.static)
    if args.trace_port:
        start_trace_viewer(app, args.host, args.trace_port)
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
