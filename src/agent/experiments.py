"""Experiment pages: what each discovery run of a model taught, in the wiki.

    wiki/experiments/<model>/<run_id>.md     one page per run; <model> is cfg.run.name

A page is written when a discovery run ends and revised when an evaluation of
its features ends - with the evaluation's metrics and the inference on the
target cases. Its facts are the harness's, read from the run's and the
evaluation's own files; the reflection is the model's, from those facts:

    ## Run              the direction, the themes drawn, the attempts, the features kept
    ## What helped      the reflection - revised once evaluations come in
    ## What did not
    ## Why
    ## Evaluation       per evaluation: verdicts, test gains, capture, SHAP ranks, and
                        how much sooner the new models flag the target cases
    ## Next             what a later run should try, or stop trying

Only the model's own runs may read its pages (agent.wiki.Access), and the
discovery agent sees them in its brief. Each write is one commit of the wiki.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from agent.events import read_events
from agent.points import Point, next_id, parse, render, replace, similar
from agent import wiki as _wiki
from agent.wiki import WIKI_DIR, WRITE_LOCK, ensure_wiki, frontmatter, git, index, sections

__all__ = ["Reflection", "page_id", "after_run", "after_evaluation"]

PROCESS_CHARS = 12_000       # the run's process log given at once, at most
REFLECTION = ("What helped", "What did not", "Why", "Next")


class Lesson(BaseModel):
    op: str = Field(description="add, update or remove")
    point: str = Field(default="", description="the lesson's id (kp-...), to update or remove one")
    text: str = Field(default="", description="the lesson: what a later run should do or avoid, "
                                              "and the evidence - one or two sentences")


class Reflection(BaseModel):
    title: str = Field(description="what the run explored, at most 8 plain words")
    summary: str = Field(description="one sentence: what the run taught")
    helped: str = Field(description="markdown bullets: what worked, and the evidence for it")
    did_not: str = Field(description="markdown bullets: what did not work, and the evidence")
    why: str = Field(description="markdown bullets: why, as far as the facts show")
    next: str = Field(description="markdown bullets: what a later run should try, or stop trying")
    lessons: list[Lesson] = Field(default_factory=list,
                                  description="only when an evaluation is given: changes to the "
                                              "model's lessons - add, update or remove")


REFLECT = """You keep the experiment pages of a feature-discovery agent for the credit
default model `{model}`: one page per discovery run, read by the agent's later runs
before they invent features. Reflect on this run from its facts - plainly and
briefly, for an analyst and for the agent.

Say what helped and what did not, with the evidence (features, gains, verdicts),
why as far as the facts show, and what a later run should try or stop trying.
Where an evaluation is given, it outweighs the screen: a screen gain that did not
hold on test, a feature that failed its gates, or a model that flags the target
cases sooner is what the page should be about. Do not invent numbers; use those
given. No customer names or case ids.
{current}
The run's facts:
{facts}

The run's process log:
{process}
"""

REVISE = """
The page as it is now - revise it, do not write it afresh: keep what still holds,
change what the evaluation contradicts, add what it shows.
{page}

The model's lessons - what its runs' evaluations have taught, across runs, each a
point with counts - now:
{lessons}

Give the changes this evaluation makes to them, as lessons deltas: add a lesson it
teaches that none says; update one it sharpens or contradicts (by its id); remove
one it shows wrong. A lesson guides a later run - general enough to apply beyond
these features, with the evidence. None when it teaches nothing new.
"""


def page_id(model: str, run_id: str) -> str:
    return f"experiments/{model}/{run_id}"


# --------------------------------------------------------------------- facts
def _when(ts: Any) -> str:
    """An event's time - epoch seconds - as a date and minute."""
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts)))
    except (TypeError, ValueError):
        return str(ts or "")[:16]


def _num(value: Any, digits: int = 4) -> str:
    return "-" if value is None else f"{value:+.{digits}f}" if isinstance(value, float) else str(value)


def run_facts(folder: Path) -> str:
    """The run as its files record it: direction, themes, attempts, features kept."""
    events = read_events(folder / "events.jsonl")
    started = next((e for e in events if e["event"] == "run_started"), {})
    done = next((e for e in reversed(events) if e["event"] == "run_done"), {})
    params = started.get("params") or {}
    ledger_path = folder / "ledger.json"
    ledger = [e for e in (json.loads(ledger_path.read_text()) if ledger_path.exists() else [])
              if not e.get("deleted")]
    themes = [e["theme"] for e in events if e["event"] == "theme_drawn"]
    kept = [e for e in ledger if e.get("verified")]
    lines = [f"* Run `{folder.name}`, started {_when(started.get('ts'))}; model "
             f"{params.get('model', '-')}, engine {started.get('engine') or 'any'}, levels "
             f"{', '.join(params.get('levels') or []) or '-'}, K {started.get('K', '-')}",
             (f"* Open exploration - themes drawn: {'; '.join(themes) or 'none'}"
              if started.get("explore") else f"* Direction: {started.get('direction', '')}"),
             f"* Screened {len(ledger)}, kept {len(kept)}; ended: "
             f"{done.get('stopped_because') or ('reported' if done else 'not recorded')}"]
    if kept:
        lines += ["", "| Feature | Level | Screen Gini gain | Capture gain |", "|---|---|---|---|"]
        lines += [f"| `{e['name']}` | {e.get('level') or '-'} | {_num(e.get('delta'))} | "
                  f"{_num(e.get('capture_gain'))} |" for e in kept]
    return "\n".join(lines)


def evaluation_facts(ws: Any, eval_id: str, run_id: str) -> str | None:
    """One evaluation, as far as it bears on one run's features: each one's verdict,
    test gains and SHAP rank, the combinations holding one, and the inference."""
    from agent.evaluate import evaluation_results

    rows = [r for r in evaluation_results(ws) if r["eval_id"] == eval_id and (
        r.get("run_id") == run_id or any(k.startswith(f"{run_id}:") for k in r.get("member_keys") or []))]
    if not rows:
        return None
    percent = next(iter(rows[0].get("capture_gain") or {}), None)
    lines = [f"### Evaluation {eval_id} ({_when(rows[0].get('evaluated'))})", "",
             f"| Variant | Verdict | Test Gini gain | Capture gain{f' ({percent})' if percent else ''} "
             "| SHAP rank | Note |", "|---|---|---|---|---|---|"]
    for r in rows:
        shap = next((s for s in r.get("shap") or [] if s["feature"] == r["name"]), None)
        rank = f"{shap['rank']} of {shap['of']}" if shap else "-"
        name = f"`{r['name']}`" + (f" ({', '.join(r['members'])})" if r["kind"] == "combination" else "")
        note = (r.get("reason") or r.get("not_trained") or "").replace("|", "/")[:140]
        lines.append(f"| {name} | {r.get('verdict') or '-'} | {_num(r.get('gini_gain'))} | "
                     f"{_num((r.get('capture_gain') or {}).get(percent))} | "
                     f"{rank} | {note} |")
    infer = Path(ws.cfg.agent.run_dir) / "inferences" / eval_id / "events.jsonl"
    done = next((e for e in reversed(read_events(infer)) if e["event"] == "infer_done"), None) \
        if infer.exists() else None
    if done:
        lines += ["", "Inference on the target cases - the first row each model flags, against base:"]
        for r in rows:
            s = (done.get("summaries") or {}).get(r["variant"])
            if s:
                o = s["outcomes"]
                lines.append(f"* `{r['name']}`: of {s['cases']} cases, sooner {o['earlier']}, only it "
                             f"{o['only_variant']}, same {o['same']}, later {o['later']}, only base "
                             f"{o['only_base']}, neither {o['neither']}")
    return "\n".join(lines)


def _process(folder: Path) -> str:
    path = folder / "process.md"
    if path.exists():
        return path.read_text()[:PROCESS_CHARS]
    from agent.process_log import process_report

    ledger = folder / "ledger.json"
    return process_report(read_events(folder / "events.jsonl"),
                          json.loads(ledger.read_text()) if ledger.exists() else [])[:PROCESS_CHARS]


# ---------------------------------------------------------------------- page
def _evaluations(body: str) -> dict[str, str]:
    """The page's evaluation subsections, by eval id."""
    parts = re.split(r"^(?=### Evaluation )", sections(body).get("Evaluation", ""), flags=re.M)
    return {m.group(1): p.strip() for p in parts if (m := re.match(r"### Evaluation (\S+)", p))}


def _render(run_id: str, made: Reflection, facts: str, evaluations: dict[str, str]) -> str:
    def block(text: str) -> str:
        return text.strip() or "* -"

    title = " ".join(made.title.split())
    measured = "\n\n".join(evaluations.values()) or "None yet."

    return (f"---\ntitle: {title}\nsummary: {' '.join(made.summary.split())}\n"
            f"run_id: {run_id}\n---\n# {title}\n\n"
            f"## Run\n\n{facts}\n\n## What helped\n\n{block(made.helped)}\n\n"
            f"## What did not\n\n{block(made.did_not)}\n\n## Why\n\n{block(made.why)}\n\n"
            f"## Evaluation\n\n{measured}\n\n## Next\n\n{block(made.next)}\n")


def _commit(root: Path, pid: str, message: str, also: list[str] = (), trailer: str = "",
            lines: list[str] = ()) -> str:
    ensure_wiki(root)
    index(root)
    with open(root / "log.md", "a") as log:
        log.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')} - {pid}\n\n{message}\n"
                  + "".join(f"  * {line}\n" for line in lines))
    paths = list(dict.fromkeys([f"{pid}.md", *also, "index.json", "log.md"]))
    git(root, "add", "--", *[p for p in paths if (root / p).exists()])
    git(root, "commit", "-q", "-m", message[:200], *(["-m", trailer] if trailer else []), "--", *paths)
    return git(root, "rev-parse", "--short", "HEAD").strip()


# ------------------------------------------------------------ reflection
def lessons_id(model: str) -> str:
    return f"experiments/{model}/lessons"


def _lessons_text(root: Path, model: str) -> str:
    path = root / f"{lessons_id(model)}.md"
    found = parse(lessons_id(model), "experiment", model, frontmatter(path.read_text())[1]) \
        if path.exists() else []
    return "\n".join(f"- [{p.id}] (+{p.helpful}/-{p.harmful}) {p.text}" for p in found) or "(none yet)"


def apply_lessons(root: Path, model: str, deltas: list[Lesson]) -> list[str]:
    """The lessons deltas, merged by code: an added lesson like one there already is
    left out; ids and counts are the harness's. What was done, one line each."""
    pid = lessons_id(model)
    path = root / f"{pid}.md"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\ntitle: Lessons of {model}'s runs\nsummary: What the evaluations "
                        f"of {model}'s discovery runs have taught - each a point with how often "
                        f"features after it held up or failed.\n---\n# Lessons of {model}'s runs\n\n")
    done = []
    for d in deltas:
        text = " ".join(d.text.split())
        current = path.read_text()
        mine = {p.id: p for p in parse(pid, "experiment", model, frontmatter(current)[1])}
        op = d.op.strip().lower()
        if op == "add" and text:
            twin = similar(text, mine.values())
            if twin:
                done.append(f"lesson like {twin.id} left out: {text[:80]}")
                continue
            new = next_id(root)
            path.write_text(current.rstrip() + "\n" + render(Point(new, pid, model, "", text)) + "\n")
            done.append(f"lesson {new} added: {text[:100]}")
        elif op == "update" and d.point in mine and text:
            mine[d.point].text = text
            path.write_text(replace(current, d.point, render(mine[d.point])))
            done.append(f"lesson {d.point} updated: {text[:100]}")
        elif op == "remove" and d.point in mine:
            path.write_text(replace(current, d.point, ""))
            done.append(f"lesson {d.point} removed")
    return done


def feedback(ws: Any, eval_id: str, root: Path) -> tuple[list[str], list[str]]:
    """The evaluation's verdicts on the points behind its features: a feature that
    passed counts one helpful for each point its idea cited, one that failed one
    harmful - once per evaluation and feature. What was counted, and the pages."""
    from agent.evaluate import evaluation_results
    from agent.points import count

    model = ws.cfg.run.name
    seen_path = root / "experiments" / model / "feedback.json"
    seen = json.loads(seen_path.read_text()) if seen_path.exists() else {}
    deltas: dict[str, list[int]] = {}
    lines, applied = [], {}
    for r in evaluation_results(ws):
        if r["eval_id"] != eval_id or r["kind"] != "feature" or r.get("verdict") not in ("PASS", "FAIL"):
            continue
        key = f"{eval_id}:{r['run_id']}:{r['name']}"
        folder = Path(ws.cfg.agent.run_dir) / str(r["run_id"])
        if key in seen or not folder.exists():
            continue
        ledger = json.loads((folder / "ledger.json").read_text()) if (folder / "ledger.json").exists() else []
        entry = next((e for e in ledger if e.get("name") == r["name"]), {})
        ideas = json.loads((folder / "ideas.json").read_text()) if (folder / "ideas.json").exists() else []
        idea = next((i for i in ideas if i.get("name") == entry.get("idea")), {})
        cited = [c for c in idea.get("sources") or [] if c.startswith("kp-")]
        good = r["verdict"] == "PASS"
        for c in cited:
            deltas.setdefault(c, [0, 0])[0 if good else 1] += 1
        applied[key] = {"verdict": r["verdict"], "idea": entry.get("idea"), "points": cited}
        if cited:
            lines.append(f"`{r['name']}` {r['verdict']} (idea {entry.get('idea')}): "
                         f"{'+1 helpful' if good else '+1 harmful'} to {', '.join(cited)}")
    if not applied:
        return [], []
    from agent.points import points as all_points

    before = all_points(root)
    counted = count(root, {k: (v[0], v[1]) for k, v in deltas.items()})
    seen_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path.write_text(json.dumps({**seen, **applied}, indent=2) + "\n")
    pages = sorted({f"{before[k].page}.md" for k in counted})
    return lines, [*pages, f"experiments/{model}/feedback.json"]


def _ask(cfg: Any, prompt: str) -> Reflection:
    from agent.wiki_ingest import _ask as ask

    return ask(cfg, "wiki_experiment", prompt, Reflection)


Reflect = Callable[[str], Reflection]


def after_run(ws: Any, folder: Path, reflect: Reflect | None = None,
              root: Path | None = None) -> dict[str, Any] | None:
    """Write the page of a discovery run that ended - None for a run with nothing
    screened (it errored before it started, or was stopped at once)."""
    root = root or _wiki.WIKI_DIR
    folder, root = Path(folder), Path(root)
    if not (folder / "ledger.json").exists():
        return None
    model, run_id = ws.cfg.run.name, folder.name
    reflect = reflect or (lambda prompt: _ask(ws.cfg, prompt))
    facts = run_facts(folder)
    with WRITE_LOCK:
        ensure_wiki(root)
        pid = page_id(model, run_id)
        path = root / f"{pid}.md"
        kept = _evaluations(frontmatter(path.read_text())[1]) if path.exists() else {}
        made = reflect(REFLECT.format(model=model, current="", facts=facts, process=_process(folder)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_render(run_id, made, facts, kept))
        commit = _commit(root, pid, f"Experiment {run_id}: {made.summary}", trailer=f"run/{run_id}")
    return {"page": pid, "commit": commit}


def after_evaluation(ws: Any, eval_id: str, reflect: Reflect | None = None,
                     root: Path | None = None) -> list[dict[str, Any]]:
    """Revise the page of each run whose features an evaluation measured: its
    results go in, and the reflection is revised in their light."""
    root = root or _wiki.WIKI_DIR
    root = Path(root)
    events = read_events(Path(ws.cfg.agent.run_dir) / "evaluations" / eval_id / "events.jsonl")
    started = next((e for e in events if e["event"] == "eval_started"), None)
    if started is None or not any(e["event"] == "eval_done" for e in events):
        return []
    run_ids = sorted({f["run_id"] for f in started.get("features") or [] if f.get("run_id")})
    reflect = reflect or (lambda prompt: _ask(ws.cfg, prompt))
    out = []
    for run_id in run_ids:
        folder = Path(ws.cfg.agent.run_dir) / run_id
        facts_now = evaluation_facts(ws, eval_id, run_id)
        if facts_now is None or not folder.exists():
            continue
        pid = page_id(ws.cfg.run.name, run_id)
        path = root / f"{pid}.md"
        if not path.exists():
            after_run(ws, folder, reflect, root)
        if not path.exists():
            continue
        with WRITE_LOCK:
            counted, counted_pages = (feedback(ws, eval_id, root) if not out else ([], []))
            body = frontmatter(path.read_text())[1]
            evaluations = {**_evaluations(body), eval_id: facts_now}
            facts = run_facts(folder)
            model = ws.cfg.run.name
            made = reflect(REFLECT.format(
                model=model, facts=facts + "\n\n## Evaluation\n\n" + "\n\n".join(evaluations.values()),
                process=_process(folder), current=REVISE.format(page=body.strip(),
                                                               lessons=_lessons_text(root, model))))
            path.write_text(_render(run_id, made, facts, evaluations))
            learned = apply_lessons(root, model, made.lessons) if made.lessons else []
            commit = _commit(root, pid, f"Experiment {run_id}, evaluated in {eval_id}: {made.summary}",
                             also=[*counted_pages, *([f"{lessons_id(model)}.md"] if learned else [])],
                             trailer=f"evaluation/{eval_id}", lines=[*counted, *learned])
        out.append({"page": pid, "commit": commit, "counted": counted, "lessons": learned})
    return out
