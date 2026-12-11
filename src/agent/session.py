"""One direction run: its parameters, its state, its events, its approvals.

The agent never touches this directly - it calls tools (``agent.tools``), and
each tool is a function over the session. Keeping the logic out of the LLM
layer is what lets it be tested with no model at all, and lets the server
drive the same session the CLI does.

Every step is an event (:class:`agent.events.EventLog`); every script the
agent writes goes out as a ``code_status`` event, so all code is visible.

A run's **parameters** are the analyst's choices for this direction - K, the
model, the engine, the gates a feature must clear (Gini gain, capture-rate
gain), which levels (L1, L2, L3) and which sources the agent may use.
They default to the config's ``agent`` section and are recorded in
``run_started``.

Two steps wait for the analyst, through an :class:`Approver`: confirming a
linkage, and an L3 data pull. Everything else runs on its own.
"""

from __future__ import annotations

import json
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from agent.events import EventLog, run_logged
from agent.execution import spark_available
from agent.workspace import Workspace

__all__ = ["Decision", "Approver", "AutoApprover", "Session", "RunParams", "SKILLS_DIR",
           "LEVELS", "FEATURE_LEVELS", "load_skills"]

SKILLS_DIR = Path(__file__).parent / "skills"   # appended to every brief in full
FEATURE_LEVELS = ("L1", "L2")
LEVELS = (*FEATURE_LEVELS, "L3")
# Runs saved before the levels were renamed still open.
_RENAMED = {"L1a": "L1", "L1b": "L1", "L2c": "L2"}
# The skills each kind of run is briefed with.
SKILLS_FOR = {"direction": ("ideas", "data_sourcing", "feature", "evaluate"),
              "linkage": ("data_sourcing",)}


@dataclass
class Decision:
    approved: bool
    note: str = ""


class Approver(Protocol):
    def request(self, kind: str, payload: dict[str, Any]) -> Decision: ...


class AutoApprover:
    """Approves everything. For tests and fully unattended synthetic runs."""

    def __init__(self, approve: bool = True, note: str = ""):
        self.approve, self.note = approve, note

    def request(self, kind: str, payload: dict[str, Any]) -> Decision:
        return Decision(self.approve, self.note)


def load_skills() -> dict[str, dict[str, str]]:
    """Skill files: YAML-ish frontmatter (name, description) then the body."""
    skills = {}
    for path in sorted(SKILLS_DIR.glob("*.md")):
        text = path.read_text()
        meta, body = {}, text
        if text.startswith("---"):
            head, body = text[3:].split("---", 1)
            for line in head.strip().splitlines():
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip()
        skills[meta.get("name", path.stem)] = {
            "description": meta.get("description", ""), "body": body.strip()}
    return skills


@dataclass
class RunParams:
    """The analyst's choices for one direction. None = the config's default."""
    K: int | None = None
    model: str | None = None
    engine: str | None = None
    min_gini_gain: float | None = None
    min_capture_gain: float | None = None   # None here and in the config = not gated
    levels: list[str] | None = None        # subset of LEVELS
    sources: list[str] | None = None       # source names the agent may use
    ideas_per_round: int | None = None     # ideas asked for at a time
    cases: list[str] | None = None         # wiki case ids of one area: their patterns direct the run
    # The use case's subdomain (agent.wiki.case_domain): the run is drawn from every
    # reviewed case of it - resolved to their ids in ``cases``, then kept.
    case_area: str | None = None
    # The screen's main metrics, each with the gain it must clear (an error's gain
    # is its fall); None: agent.screen_metrics, else the model family's (ugboost: the
    # aida ones), else Gini and capture by the two above.
    screen_metrics: dict[str, float] | None = None
    # The most complex a feature may be (agent.complexity levels); None:
    # agent.max_complexity, and "complex" is no limit.
    max_complexity: str | None = None

    def resolve(self, ws: Workspace) -> "RunParams":
        agent = ws.cfg.agent
        levels = list(self.levels) if self.levels is not None else list(LEVELS)
        levels = [_RENAMED.get(lv, lv) for lv in levels]
        bad = sorted(set(levels) - set(LEVELS))
        if bad:
            raise ValueError(f"unknown levels {bad}; choose from {LEVELS}")
        l3_only = [lv for lv in LEVELS if lv in levels] == ["L3"]
        if self.engine not in (None, "pandas", "spark", "sql"):
            raise ValueError(f"engine must be pandas, spark or sql, got {self.engine!r}")
        if (self.engine or agent.engine) == "spark" and not spark_available():
            raise ValueError("pyspark is not installed here: use the pandas engine")
        if self.engine == "sql" and not l3_only:
            raise ValueError("the sql engine is for data-request runs (L3 only): features are "
                             "built in pandas or spark")
        known = list(ws.sources())
        sources = list(self.sources) if self.sources is not None else known
        capture = self.min_capture_gain if self.min_capture_gain is not None \
            else agent.min_capture_gain
        from validation import plugins
        from validation.config import PROJECT_ROOT

        plugins.load(ws.cfg.plugins, PROJECT_ROOT)
        chosen = self.screen_metrics if self.screen_metrics is not None else agent.screen_metrics
        if chosen is None:
            chosen = plugins.screen_metrics(ws.cfg)   # else the family's (ugboost: aida)
        if chosen is None:
            chosen = {"adj_gini": float(agent.min_gini_gain if self.min_gini_gain is None
                                        else self.min_gini_gain),
                      **({} if capture is None else {"capture": float(capture)})}
        measurable = {*plugins.metrics_for(ws.cfg.model.task, ws.cfg.model.family), "capture"}
        unknown = sorted(set(chosen) - measurable)
        if unknown or not chosen:
            raise ValueError(f"screen metrics {unknown or 'none chosen'}: choose from "
                             f"{sorted(measurable)}")
        from agent.complexity import LEVELS as COMPLEXITY

        cap = self.max_complexity or agent.max_complexity or "complex"
        if cap not in COMPLEXITY:
            raise ValueError(f"max_complexity must be one of {list(COMPLEXITY)}, got {cap!r}")
        cases, case_area = None, None
        if self.case_area or self.cases:
            from agent import wiki

            if not wiki.case_domain(ws.cfg):
                raise ValueError("no subdomain to draw reviewed cases from: set agent.wiki.domain "
                                 "or agent.wiki.case_domain")
            ids, case_area = self.cases, self.case_area
            if case_area and not ids:       # once resolved, its ids stay (a reopened run)
                case_area, ids = area_cases(ws, case_area)
            cases = [p.case_id for p in wiki.chosen_cases(ids, area=wiki.case_domain(ws.cfg))]
        return RunParams(
            K=int(self.K or agent.max_intents), model=self.model or agent.llm.model,
            # A data-request run's output is BigQuery SQL; its local checks still
            # run on the configured engine (Session.local_engine).
            engine="sql" if l3_only else (self.engine or agent.engine),
            min_gini_gain=float(agent.min_gini_gain if self.min_gini_gain is None
                                else self.min_gini_gain),
            min_capture_gain=None if capture is None else float(capture),
            levels=[lv for lv in LEVELS if lv in levels],
            sources=[s for s in sources if s in known],
            ideas_per_round=max(3, int(self.ideas_per_round or agent.ideas_per_round)),
            cases=cases, case_area=case_area, screen_metrics={k: float(v) for k, v in chosen.items()},
            max_complexity=cap)



def area_cases(ws: Workspace, area: str) -> tuple[str, list[str]]:
    """The subdomain a run is drawn from whole, and the ids of its reviewed cases; a
    ValueError when it is not the use case's (agent.wiki.case_domain) or has no case."""
    from agent import wiki

    area = area.strip().strip("/")
    allowed = wiki.case_domain(ws.cfg)
    if area != allowed:
        raise ValueError(f"{area} is not {allowed or 'set'}: this use case draws its runs from "
                         "the cases of agent.wiki.case_domain only")
    ids = [p.case_id for p in wiki.cases_of(area)]
    if not ids:
        raise ValueError(f"no reviewed case with patterns in {area}")
    return area, ids


def metric_label(ws: Workspace, name: str) -> str:
    """A screen metric as the analyst reads it: Gini, capture rate at the top x%,
    or a registered metric's label."""
    if name == "capture":
        return f"capture rate (top {ws.cfg.discovery.capture_percent * 100:g}%)"
    from validation import plugins

    entry = plugins.METRICS.get(name)
    return "Gini" if name == "adj_gini" else (entry.label if entry else name)


def screen_metric_choices(ws: Workspace) -> list[dict[str, Any]]:
    """The metrics a run may screen on: every registered one of the model's task, and
    capture rate - each with which way is better."""
    from validation import plugins
    from validation.config import PROJECT_ROOT

    plugins.load(ws.cfg.plugins, PROJECT_ROOT)
    out = [{"name": n, "label": metric_label(ws, n), "help": plugins.METRICS[n].help,
            "higher_is_better": plugins.METRICS[n].higher_is_better,
            "source": plugins.METRICS[n].source}
           for n in sorted(plugins.metrics_for(ws.cfg.model.task, ws.cfg.model.family), key=lambda n: n != "adj_gini")]
    out.insert(1 if out and out[0]["name"] == "adj_gini" else 0,
               {"name": "capture", "label": metric_label(ws, "capture"),
                "help": "The share of the target in the top scores", "higher_is_better": True,
                "source": "built-in"})
    return out

# A mixed run's levels in priority order: L2 builds on additional data, so it
# leads when a linked source is allowed; then L1; then L3, the costliest.
LEVEL_PRIORITY = ("L2", "L1", "L3")

# A run may make this many attempts per result it aims for (K).
ATTEMPTS_PER_RESULT = 3


def level_quota(ws: Workspace, params: RunParams, seed: str) -> dict[str, int]:
    """How a run's target of K results splits across its levels.

    Each of the K results draws a level at random, with the config's
    probabilities p1 > p2 > p3 taken in priority order over the levels the
    run allows - L2 only when a linked source is among its sources. L3 always has
    room: when the scopes are spent, a request looks beyond scope. Seeded by the
    run id, so the split is fixed for the run and on record.
    """
    linked = any(ws.linkage_path(s).exists() for s in params.sources or [])
    order = [lv for lv in LEVEL_PRIORITY if lv in params.levels and (lv != "L2" or linked)]
    order = order or list(params.levels)
    if len(order) == 1:
        return {order[0]: int(params.K)}
    weights = list(ws.cfg.agent.level_weights)[: len(order)]
    draws = random.Random(seed).choices(order, weights=weights, k=int(params.K))
    return {lv: draws.count(lv) for lv in order}


@dataclass
class Session:
    ws: Workspace
    direction: str
    approver: Approver = field(default_factory=AutoApprover)
    params: RunParams = field(default_factory=RunParams)
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S_")
                        + uuid.uuid4().hex[:4])
    listeners: list[Callable[[dict[str, Any]], None]] = field(default_factory=list)
    # "direction" - discover features; "linkage" - the setup step where the
    # agent writes one source's linkage for the analyst to confirm.
    kind: str = "direction"
    source: str | None = None
    # No direction from the user: an open exploration. The agent draws a theme
    # from the pool each round (agent.themes.draw_theme).
    explore: bool = False

    def access(self) -> Any:
        """What this run may read in the wiki: the model's access, and its chosen cases."""
        from agent import wiki

        return wiki.access_for(self.ws.cfg, self.params.cases)

    @staticmethod
    def folder_for(ws: Workspace, run_id: str, kind: str = "direction") -> Path:
        root = Path(ws.cfg.agent.run_dir)
        return (root / "linkage" / run_id) if kind == "linkage" else (root / run_id)

    @classmethod
    def resume(cls, ws: Workspace, run_id: str, kind: str = "direction",
               **kwargs: Any) -> "Session":
        """Reopen a past run - its events and ledger - to show or evaluate it."""
        folder = cls.folder_for(ws, run_id, kind)
        if not (folder / "events.jsonl").exists():
            raise FileNotFoundError(f"no {kind} run {run_id} under {ws.cfg.agent.run_dir}")
        log = EventLog(folder, run_id)
        started = next((e for e in log.events if e["event"] == "run_started"), {})
        params = RunParams(**{k: v for k, v in (started.get("params") or {}).items()
                              if k in RunParams.__dataclass_fields__})
        params.K = params.K or started.get("K")
        params.sources = [s for s in (params.sources or []) if s in ws.sources()] or None
        if params.cases:                     # shown again even if its cases left the wiki since
            from agent import wiki

            try:
                wiki.chosen_cases(params.cases)
            except (ValueError, OSError):
                params.cases = params.case_area = None
        session = cls(ws, started.get("direction", ""), run_id=run_id, params=params,
                      explore=bool(started.get("explore")),
                      kind=kind, source=started.get("source"), **kwargs)
        ledger = folder / "ledger.json"
        session.ledger = json.loads(ledger.read_text()) if ledger.exists() else []
        requests = folder / "data_requests.json"
        session.data_requests = json.loads(requests.read_text()) if requests.exists() else []
        from agent.board import run_ideas

        session.ideas = run_ideas(folder)
        session.quota = started.get("quota") or session.quota
        session.attempts = len(session.ledger) + len(session.data_requests)
        session.finished = any(e["event"] == "run_done" for e in log.events)
        return session

    def __post_init__(self):
        self.params = self.params.resolve(self.ws)
        self.K = self.params.K
        self.run_dir = self.folder_for(self.ws, self.run_id, self.kind)
        self.log = EventLog(self.run_dir, self.run_id)
        self.log.listeners.extend(self.listeners)
        self.listeners = self.log.listeners
        self.events = self.log.events
        self.base_path = self.run_dir / "base.parquet"
        if not self.base_path.exists():
            self.ws.write_base(self.base_path)
        everything = load_skills()
        wanted = ("ideas", "data_sourcing") if self.l3_only else SKILLS_FOR[self.kind]
        self.skills = {n: everything[n] for n in wanted if n in everything}
        self.ledger: list[dict[str, Any]] = []
        self.data_requests: list[dict[str, Any]] = []
        self.attempts = 0                     # proposals made: screens and requests
        self.finished = False
        self.cancelled = False
        self.stopped_because = ""
        self.linked: dict[str, str] = {}      # source -> its linked rows this run
        # name -> an aggregate of a source, defined this run, and its linked rows (path)
        self.aggregates: dict[str, dict[str, Any]] = {}
        self.shot_round: int | None = None    # taken when the agent first reads shots
        # Ideas first (agent.tools.ideas): the runner requires them before any
        # proposal; tools called directly - tests, scripts - do not.
        self.ideas: list[dict[str, Any]] = []
        self.quota: dict[str, int] = (level_quota(self.ws, self.params, self.run_id)
                                      if self.kind == "direction" else {})
        self.ideas_required = False
        self.focus: list[str] = []            # the upcoming round's focus engines
        self.focus_drawn: dict[int, list[str]] = {}   # per round, as drawn (agent.engines)
        self.report_refusals = 0              # early reports sent back (agent.tools.report)
        # Exhaustion reported at half the target or less: sent back once a run to
        # rethink (agent.tools.report.rethink); its words lead the next round's request.
        self.rethought = False
        self.rethink = ""
        self.gated = False                    # the runner's checks on reports (agent.tools.report)
        # Ideas in rounds (agent.tools.ideas): this round's ideas, the attempts made
        # on them, and whether the round is spent - the runner then asks for more.
        self.round = 0
        self.themes_drawn: dict[int, str] = {}   # an exploration's theme, per round
        self.round_ideas: list[dict[str, Any]] = []
        # Earlier runs' ideas the agent carried into this run's draw, by key (agent.board).
        self.carried: list[str] = []
        self.earlier_ideas: list[dict[str, Any]] | None = None
        self.preloaded: list[str] | None = None
        self.ideas_asked: set[str] = set()   # ideas asked whether they restate an earlier one
        self.round_attempts = 0
        self.round_spent = False
        self.round_results = 0                # results when this round began
        self.failed_streak = 0                # feature scripts failed in a row (agent.tools.screen)
        self.probed = False                   # a run_probe ran: the first screen may go

    @property
    def local_engine(self) -> str:
        """Where agent-written code runs: a linkage job's on the linkage engine; an sql
        run's (a challenge's construction, on the screen rows) on pandas; a direction's
        on the run's engine."""
        if self.kind == "linkage":
            return self.ws.cfg.agent.linkage_engine
        return "pandas" if self.params.engine == "sql" else self.params.engine

    @property
    def l3_only(self) -> bool:
        """A data-request run: no features screened; the agent proposes data requests -
        within a scope (SQL) or beyond scope - and aims for K the challenge keeps."""
        return self.kind == "direction" and self.params.levels == ["L3"]

    # ----------------------------------------------------------------- events
    def emit(self, event: str, **payload: Any) -> dict[str, Any]:
        return self.log.emit(event, **payload)

    # ------------------------------------------------------- target, attempts
    # K is a target: the results a run aims for - verified features (L1/L2) and
    # kept requests (L3). A failed attempt does not count against it; attempts
    # are capped at ATTEMPTS_PER_RESULT x K, so a hard direction still ends.
    @property
    def max_attempts(self) -> int:
        return ATTEMPTS_PER_RESULT * self.K

    def results_at(self, level: str) -> int:
        """Results so far at a level: verified features, or requests the challenge
        kept (an approved one, from runs before requests were challenged everywhere)."""
        if level == "L3":
            return sum(1 for r in self.data_requests
                       if r.get("status") == "kept" or r.get("approved") is True)
        return sum(1 for e in self.ledger
                   if e.get("level") == level and e.get("verified") and not e.get("deleted"))

    def pending_at(self, level: str) -> int:
        """Proposals that may still become results: requests awaiting the challenge."""
        if level != "L3":
            return 0
        return sum(1 for r in self.data_requests if r.get("status") == "proposed")

    def take_attempt(self) -> None:
        self.attempts += 1
        self.round_attempts += 1

    def give_back_attempt(self) -> None:
        self.attempts -= 1
        self.round_attempts -= 1

    def round_over(self) -> str | None:
        """After as many attempts as the round brought ideas - each drawn over every
        round's ideas, so an earlier idea can take them - while results are still wanted
        and attempts remain, and no request awaits its challenge, the round is spent
        and the next one is asked for: new ideas join the draw. Returns the word to the
        agent, or None."""
        if (not self.round_ideas or self.round_attempts < len(self.round_ideas)
                or self.wanted() == 0 or self.attempts >= self.max_attempts
                or self.pending_at("L3")):
            return None
        self.round_spent = True
        return (f"round {self.round}'s ideas are used ({self.budget()}). Stop here - the next "
                "round of ideas comes next.")

    def results(self) -> int:
        return sum(self.results_at(lv) for lv in ("L1", "L2", "L3"))

    def wanted(self, level: str | None = None) -> int:
        """Results still wanted - at a level of a mixed run's target mix, or in all."""
        if len(self.quota) > 1:
            levels = [level] if level else list(self.quota)
            return sum(max(self.quota.get(lv, 0) - self.results_at(lv) - self.pending_at(lv), 0)
                       for lv in levels)
        pending = sum(self.pending_at(lv) for lv in ("L1", "L2", "L3"))
        return max(self.K - self.results() - pending, 0)

    def target_met(self, level: str) -> str | None:
        """Why no more proposals are taken at a level, or None while results are wanted."""
        if self.attempts >= self.max_attempts:
            return (f"all {self.max_attempts} attempts are used ({self.budget()}); "
                    "call report_findings")
        if self.wanted(level) > 0:
            return None
        if len(self.quota) > 1 and self.wanted() > 0:
            return (f"this run's {level} target is met ({self.results_at(level)} of "
                    f"{self.quota.get(level, 0)}); still wanted: {self.targets_left()}. "
                    "Nothing was spent.")
        waiting = sum(self.pending_at(lv) for lv in ("L1", "L2", "L3"))
        return (f"the target of {self.K} is met ({self.budget()})"
                + (f" once {waiting} proposal(s) are challenged - challenge them" if waiting
                   else "; call report_findings") + ". Nothing was spent.")

    def targets_left(self) -> str:
        return ", ".join(f"{lv} {self.wanted(lv)}" for lv in self.quota)

    def budget(self) -> str:
        noun = "kept requests" if self.l3_only else "results"
        text = (f"{self.results()}/{self.K} {noun}, {self.attempts}/{self.max_attempts} "
                "attempts used")
        return f"{text}; still wanted by level: {self.targets_left()}" if len(self.quota) > 1 else text

    def start(self) -> None:
        p = self.params
        self.emit("run_started", direction=self.direction, explore=self.explore, K=self.K,
                  engine=p.engine,
                  max_attempts=self.max_attempts,
                  quota=self.quota,
                  kind=self.kind, source=self.source, skills=list(self.skills),
                  params={"K": p.K, "model": p.model, "engine": p.engine,
                          "ideas_per_round": p.ideas_per_round,
                          "min_gini_gain": p.min_gini_gain,
                          "min_capture_gain": p.min_capture_gain,
                          "levels": p.levels, "sources": p.sources, "cases": p.cases,
                          "case_area": p.case_area,
                          "screen_metrics": p.screen_metrics,
                          "max_complexity": p.max_complexity,
                          # the mode it ran in (agent.modes): screened, or verified by running
                          "mode": self.ws.mode.name},
                  sources=[s.summary() for n, s in self.ws.sources().items()
                           if n in p.sources])

    def ask(self, kind: str, payload: dict[str, Any]) -> Decision:
        """Wait for the analyst, with the request and the answer both on record."""
        req_id = f"r{len(self.events):04d}"
        self.emit("approval_required", req_id=req_id, kind=kind, **payload)
        decision = self.approver.request(kind, {"req_id": req_id, "kind": kind, **payload})
        self.emit("approval_resolved", req_id=req_id, kind=kind,
                  approved=decision.approved, note=decision.note)
        return decision

    # -------------------------------------------------------------- run code
    def allowed(self, source: str) -> str | None:
        if source not in self.params.sources:
            return (f"{source!r} is not available in this run; the analyst allowed "
                    f"{self.params.sources or 'no sources'}")
        return None

    def raw_paths(self) -> dict[str, str]:
        """Each allowed source as the agent sees it - in probes, sizes and samples:
        the source itself (its ``_fe`` file when there is one, Source.discovery_path),
        never the screen cut, so what it proposes does not depend on the cut."""
        return {n: str(s.discovery_path) for n, s in self.ws.sources().items()
                if s.usable and n in self.params.sources}

    def build_paths(self) -> dict[str, str]:
        """What a linkage or an aggregate reads to build for the screen ids: the
        screen customers' rows once a confirmed linkage has cut them
        (agent.extracts) - the same values, read faster - else the source."""
        from agent.extracts import cached_extract

        out = self.raw_paths()
        for n, path in out.items():
            if info := self.ws.linkage_info(n):
                out[n] = cached_extract(self.ws, n, path, info.get("key") or []) or path
        return out

    def run(self, code: str, mode: str, *, intent: str, level: str | None = None,
            title: str = "", base_path: Path | None = None, engine: str | None = None,
            **kwargs: Any):
        """Run agent-written code - on the run's engine, or the one given (a linkage
        runs on its own engine, whatever the run's)."""
        agent = self.ws.cfg.agent
        # A linkage or an aggregate reads a whole source; a feature or probe works on
        # the screen rows.
        timeout = agent.timeouts.linkage_s if mode in ("linkage", "aggregate") \
            else agent.timeouts.screen_s
        return run_logged(self.log, code, mode, engine=engine or self.local_engine,
                          spark_conf=agent.spark_conf,
                          id_col=self.ws.id_col, base_path=base_path or self.base_path,
                          timeout_s=timeout, intent=intent, level=level, title=title,
                          should_stop=lambda: self.cancelled, **kwargs)

    # ---------------------------------------------------------------- ledger
    def save_ledger(self) -> None:
        (self.run_dir / "ledger.json").write_text(json.dumps(self.ledger, indent=2, default=str))

    def verified(self) -> list[dict[str, Any]]:
        return [e for e in self.ledger if e["verified"] and not e.get("deleted")]

    def delete_intent(self, name: str) -> bool:
        """Drop one intent from the pool. The trace keeps it, marked deleted."""
        # A name can recur in a run (a failed script, then its fix): the verified one first.
        live = [e for e in self.ledger if e["name"] == name and not e.get("deleted")]
        entry = next((e for e in live if e.get("verified")), live[-1] if live else None)
        if entry is None:
            return False
        entry["deleted"] = True
        self.save_ledger()
        self.emit("intent_deleted", name=name, intent=entry["intent"])
        return True

    def delete_request(self, intent: str) -> bool:
        """Take one data request off the request set. The trace keeps it, marked
        deleted; later runs no longer count its data as asked for."""
        entry = next((r for r in self.data_requests
                      if r.get("intent") == intent and not r.get("deleted")), None)
        if entry is None:
            return False
        entry["deleted"] = True
        self.save_requests()
        self.emit("request_deleted", intent=intent, source_name=entry.get("source_name"))
        return True

    # ------------------------------------------------------------------- end
    def save_requests(self) -> None:
        from agent.tools.data_pull import save_requests

        save_requests(self)

    def _write_process_log(self) -> None:
        """process.md for the run, and its attempts in the cross-run log - a record
        must never be able to break the run it records."""
        from agent.process_log import write_process_log

        try:
            write_process_log(self.run_dir, self.events, self.ledger,
                              Path(self.ws.cfg.agent.run_dir))
        except Exception as error:  # noqa: BLE001
            logging.getLogger(__name__).warning("process log not written for %s: %s",
                                                self.run_id, error)

    def end(self, summary: str, stopped_because: str = "agent reported") -> dict[str, Any]:
        if not self.finished:
            self.finished = True
            self.stopped_because = stopped_because
            self.emit("run_done", summary=summary, stopped_because=stopped_because,
                      results=self.results(), attempts=self.attempts, K=self.K,
                      verified=[e["name"] for e in self.ledger if e["verified"]])
            if self.kind == "direction":
                self._write_process_log()
        return {"ok": True}
