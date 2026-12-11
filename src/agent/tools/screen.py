"""Build one feature on the screen rows, check it, and score it against base. One attempt.

The feature's script runs out of process (``agent.execution``); its column is
then handed to the discovery screen (``discovery.screen.Screener``), whose
guards (``discovery.guards``: finite values, no spikes, not redundant with a
base column) run before the fit. The analyst's gates decide what is verified:
each of the run's screen metrics (``screen_metrics``: Gini and capture rate by
default, or any registered metric of the task) must gain more than its minimum.

Before the fit, the cheap checks (``agent.checks``), each in milliseconds:

* **C0 - seen before?** Before the script runs: the same code as an earlier
  feature (names and comments aside) is refused, and one that means much the
  same must say what differs. After it runs: identical values to an earlier
  feature (``agent.memory``) are refused. A refusal gives the attempt back.
* **C1 - redundancy with the model?** On the built values: a feature whose
  |Spearman rho| with a model column passes the limit fails without the fit. **C2 - signal?** is measured too
  (the variable Gini: the feature alone as a score for y) and recorded -
  information only, unless the config makes it a gate
  (``agent.checks.min_variable_gini``).

Every feature records what the checks measured (``checks``) and its idea, so
the board (``agent.board``) shows it. An idea whose features carry no signal is
not refused: each reply gives the round's ideas in a fresh Thompson-sampled
order (``work_next``), where it now draws low and comes later.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from typing import Any

import pandas as pd

from agent._child import _schema, is_parts
from agent.board import idea_for, idea_of, order_ideas, round_board, session_ideas  # noqa: F401 - idea_of, for callers
from agent.aggregates import linkage_time_column
from agent.checks import code_fingerprint, model_checks, nearest_meaning
from agent.complexity import LEVELS as COMPLEXITY, construction, over as over_cap
from agent.execution import check_code, check_columns, check_loops, check_pandas, pitfall
from agent.memory import earlier_features, save_values, same_feature
from agent.model_history import history_of
from agent.session import FEATURE_LEVELS, Session
from agent.tools.ideas import ideas_needed
from agent.tools.linkage import ensure_linked

__all__ = ["screen_feature"]

log = logging.getLogger(__name__)


def known_columns(session: Session) -> frozenset[str]:
    """Every column a feature's frames can have: the model rows' (not the target),
    each allowed source's - its own and what its linkage adds - the run's aggregates',
    and the frames' names. Kept on the session until an aggregate is added."""
    import ast

    from agent._child import _schema

    ws = session.ws
    key = tuple(sorted(session.aggregates))
    cached = getattr(session, "_known_columns", None)
    if cached and cached[0] == key:
        return cached[1]
    known = {c for c in ws.screen.columns if c != ws.target} | {ws.id_col, "as_of"}
    for name, path in session.raw_paths().items():
        source = ws.sources()[name]
        known |= {name, *source.columns}
        try:
            known |= set(_schema(path))
        except Exception:  # noqa: BLE001 - its catalog columns stand
            pass
        linkage = ws.linkage_path(name)
        if linkage.exists():                       # the columns link() makes
            try:
                known |= {n.value for n in ast.walk(ast.parse(linkage.read_text()))
                          if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            except SyntaxError:
                pass
    for name, entry in session.aggregates.items():
        known |= {name, *entry.get("columns", [])}
    found = frozenset(known)
    session._known_columns = (key, found)
    return found


def screen_feature(session: Session, name: str, description: str, level: str,
                   code: str, differs: str = "", idea: str = "") -> dict[str, Any]:
    ws, p = session.ws, session.params
    if session.finished:
        return {"ok": False, "error": "the run is finished"}
    if (missing := ideas_needed(session)):
        return missing
    if session.failed_streak >= FAILED_STREAK:
        return {"ok": False, "error": (
            f"{session.failed_streak} scripts in a row failed - look before the next attempt: "
            "run_probe to print the columns, dtypes and a few rows of the frames you use, "
            "then screen again. Nothing was spent.")}
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
        return {"ok": False, "error": f"{name!r} is not a valid column name"}
    idea, problem = idea_for(session, idea, name)
    if problem:
        return {"ok": False, "error": problem}
    # A name is taken by a base column or a feature that was built - in this run or
    # an earlier one. A script that failed built nothing: its name is free for the
    # fixed script.
    if name in ws.base_features:
        return {"ok": False, "error": f"{name!r} is already taken; choose a new name"}
    if (owner := next((e for e in earlier_features(session)
                       if e["name"] == name and _built(e)), None)):
        where = "this run" if owner["run_id"] == session.run_id else f"run {owner['run_id']}"
        return {"ok": False, "error": f"{name!r} is already taken by a feature of {where}; "
                                      "choose a new name"}
    allowed_levels = [lv for lv in FEATURE_LEVELS if lv in p.levels]
    if level not in allowed_levels:
        return {"ok": False, "error": f"level must be one of {allowed_levels} in this run"}
    if (problem := session.target_met(level)):
        return {"ok": False, "error": problem}
    named = set(re.findall(r"sources\[\s*['\"]([^'\"]+)['\"]\s*\]", code))
    if (unknown := sorted(named - set(ws.sources()) - set(session.aggregates))):
        aggregates = f" and the aggregates {sorted(session.aggregates)}" if session.aggregates else ""
        return {"ok": False, "error": (
            f"no source {unknown} - the sources are {sorted(session.params.sources)}{aggregates}. "
            "A data request is not data: its pull exists only once the analyst drops the "
            "result in the additional data folder, where it appears as a source. An "
            "aggregate exists once define_aggregate has made it. Nothing was spent.")}
    quoted = lambda n: re.search(rf"['\"]{re.escape(n)}['\"]", code)        # noqa: E731
    used = [s for s in ws.sources() if quoted(s)]
    summarised = [a for a in session.aggregates if quoted(a)]
    # L1: the model database alone. L2: any additional data - a source or an aggregate.
    if level == "L1" and (used or summarised):
        return {"ok": False, "error": (
            f"it reads additional data ({', '.join(used + summarised)}) - that is L2; L1 is "
            "the model database alone. Resend it as L2. Nothing was spent.")}
    if level == "L2" and not (used or summarised):
        return {"ok": False, "error": (
            "it reads no additional data - only model columns, which is L1. Resend it as "
            "L1, or build it on a source or an aggregate. Nothing was spent.")}
    for source in used:
        if (problem := session.allowed(source)) or (problem := ensure_linked(session, source)):
            return {"ok": False, "error": problem}

    # The code guard reads the script without running it: a refusal costs nothing,
    # like every other check above. (run_code applies it again, for every mode.)
    if (problem := check_code(code) or check_loops(code) or check_pandas(code, "feature")
            or check_columns(code, known_columns(session),
                             f"The id column is {ws.id_col!r}; each frame's columns are in catalog.")):
        return {"ok": False, "error": f"{problem}. Nothing was spent."}

    # The run's complexity cap, from the code alone: nothing runs for a feature above it.
    complexity = _complexity(session, code, used, summarised)
    cap = p.max_complexity or "complex"
    if complexity and COMPLEXITY.index(complexity["level"]) > COMPLEXITY.index(cap):
        return {"ok": False, "error": (
            f"it is {complexity['level']} - this run takes features up to {cap} "
            f"({', '.join(over_cap(complexity, cap))}). "
            + " ".join(_simpler(session, complexity, cap, summarised)) + " Nothing was spent.")}

    # C0 - seen before? The code and the meaning, before anything runs.
    seen, seen_note = _seen_before(session, name, description, code, differs)
    if seen:
        return {"ok": False, "error": seen + " Nothing was spent."}

    session.take_attempt()
    intent = f"I{session.attempts}"
    code_id, run = session.run(code, "feature", intent=intent, level=level, title=name,
                               sources={**{s: session.linked[s] for s in used},
                                        **{a: session.aggregates[a]["path"] for a in summarised}})
    # `delta` is the Gini gain - the name the trace and the evaluation read.
    record = next((i for i in session.ideas if i["name"] == idea), {})
    entry = {"intent": intent, "name": name, "description": description,
             "idea": idea, "engine": record.get("engine", ""),
             "differs": differs.strip(), "checks": {"passed": False, "seen_before": seen_note},
             "level": level, "code": code, "code_id": code_id, "sources": used,
             # each aggregate it reads, as defined - evaluation recomputes it from this
             "aggregates": {a: {k: session.aggregates[a][k]
                                for k in ("source", "period", "time_column", "rule", "window_days",
                                          "key", "description", "code") if k in session.aggregates[a]}
                            for a in summarised},
             # how the feature is constructed, from its code (agent.complexity)
             "complexity": complexity,
             "delta": None, "base_score": None, "candidate_score": None,
             "capture_gain": None, "gains": {}, "coverage": None, "verified": False, "reason": ""}

    inputs: dict[str, str] = {}
    if not run.ok:
        entry["reason"] = f"script failed: {run.short_error}"
    elif run.feature != name:
        entry["reason"] = f"build() returned column {run.feature!r}, expected {name!r}"
    else:
        built = pd.read_parquet(run.out_path).set_index(ws.id_col)[name]
        values = built.reindex(ws.screen[ws.id_col]).to_numpy()
        if (twin := same_feature(session, name, values)):
            session.give_back_attempt()                   # nothing new was proposed
            return {"ok": False, "error": f"{name!r} is {twin}. Nothing was spent - "
                                          "propose something that measures a different thing "
                                          "(another window, ratio or source is fine).",
                    "budget": session.budget()}
        save_values(session, name, values)
        entry["coverage"] = round(float(pd.notna(values).mean()), 4)
        # Verified by the mode (agent.modes): screened against base, or by running.
        if ws.mode.screened:
            inputs = _screen(session, entry, name, values, complexity, used + summarised)
        else:
            _ran(entry, values)

    session.ledger.append(entry)
    session.save_ledger()
    session.emit("feature_screened", **{k: v for k, v in entry.items() if k != "code"},
                 attempts=session.attempts, results=session.results(), K=session.K)
    if entry["verified"]:
        features = session.run_dir / "features"
        features.mkdir(exist_ok=True)
        (features / f"{name}.py").write_text(code)
        session.emit("feature_verified", name=name, description=description, level=level,
                     delta=entry["delta"], capture_gain=entry["capture_gain"], intent=intent)

    reply = {"intent": intent, "name": name, "verified": entry["verified"],
             "gini_gain": entry["delta"], "capture_gain": entry["capture_gain"],
             "coverage": entry["coverage"], "reason": entry["reason"],
             "checks": {k: v for k, v in entry["checks"].items() if v is not None},
             "gains": entry["gains"], "gates": dict(p.screen_metrics),
             "budget": session.budget()}
    if inputs:
        reply["inputs"] = inputs          # what the columns it read hold: a condition no row meets
    if run.ok is False:
        reply["stdout"] = run.stdout
        # The usual cause is a column the frame does not have: show what it had.
        reply["frames"] = _frames(session, used + summarised)
        if (fix := pitfall(run.error)):
            reply["fix"] = fix
    if run.elapsed_s and run.elapsed_s > ws.cfg.agent.timeouts.slow_script_s:
        reply["slow"] = (f"the script took {run.elapsed_s:.0f}s on {len(ws.screen):,} screen rows - "
                         "it loops over rows or ids. Vectorise: filter, then groupby().agg(); "
                         "no apply, iterrows or Python loops.")
    if run.ok and (note := scale_note(session, run, chunked=any(
            is_parts(session.linked[s]) for s in used))):
        reply["scale"] = note
    # One failure tends to breed the next - patching the same code on a wrong
    # belief. Two in a row: the next screen waits for a look at the data.
    session.failed_streak = 0 if run.ok and not _empty_reason(entry) else session.failed_streak + 1
    if session.failed_streak >= FAILED_STREAK:
        reply["next"] = (f"{session.failed_streak} scripts in a row failed. Stop patching: "
                         "run_probe to print the columns and dtypes of the frames you use "
                         "(see `frames`) - the next screen waits for it. Then fix the script, "
                         "or move to a different idea.")
    if (learned := lessons(session.ledger)):
        reply["lessons"] = learned
    if session.round_ideas:
        # The board, as the run stands: each idea's standing after this feature.
        reply["ideas"] = round_board(session)
        # Which to work next: a fresh Thompson draw over every round's ideas - one whose
        # features failed draws low and comes later, never shut out; an earlier round's
        # that carried signal stays in front.
        reply["work_next"] = order_ideas(session_ideas(session), seed=f"{session.run_id}:{intent}")
    if session.wanted() == 0:
        reply["next"] = f"the target of {session.K} is reached; call report_findings with a summary"
    elif session.attempts >= session.max_attempts:
        reply["next"] = "that was the last attempt; call report_findings with a summary"
    elif (over := session.round_over()):
        reply["next"] = over
    return reply


# Failed scripts in a row before the next screen waits for a probe.
FAILED_STREAK = 2
# A projection above this share of the evaluation time limit, or of the
# machine's memory, is sent back to the agent.
SCALE_WARN_SHARE = 0.5


def _machine_mb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20
    except (ValueError, OSError, AttributeError):
        return None


def scale_note(session: Session, run: Any, chunked: bool = False) -> str | None:
    """The screen is a sample; evaluation runs the same script on the full splits.
    Scaled by the row ratio - roughly, as joins and sorts grow faster than rows -
    a script that will not finish there, or not fit, is told so now."""
    ws = session.ws
    full = ws.data_size()["full_rows"]
    if not full or full <= len(ws.screen):
        return None
    ratio = full / len(ws.screen)
    limit_s = ws.cfg.agent.timeouts.eval_s
    problems = []
    projected_s = max((run.elapsed_s or 0) - (run.setup_s or 0), 0) * ratio
    if projected_s > SCALE_WARN_SHARE * limit_s:
        problems.append(f"about {projected_s / 60:.0f} min (the limit is {limit_s / 60:.0f})")
    machine = _machine_mb()
    # On spark the work is in the JVM, not this process: only the time says anything.
    # A feature built a chunk of ids at a time holds one chunk at evaluation too.
    if session.params.engine != "spark" and run.peak_mb and machine and not chunked:
        projected_mb = run.peak_mb * ratio
        if projected_mb > SCALE_WARN_SHARE * machine:
            problems.append(f"about {projected_mb / 1024:.0f} GB of memory "
                            f"(the machine has {machine / 1024:.0f} GB)")
    if not problems:
        return None
    return (f"on the full data ({full:,} rows, {ratio:.0f}x the screen) this script would "
            f"take {' and '.join(problems)}, and fail at evaluation. Make the next one "
            "leaner: name only the columns you need, filter to the window before any "
            "join or groupby, aggregate to one row per id early, never merge two "
            "event-level frames.")


def _history_twin(name: str, description: str, past: list[dict[str, Any]],
                  session: Session) -> dict[str, Any] | None:
    """The model-history variable a feature reads like - the same name, or close in
    words - or None."""
    if not past:
        return None
    same = next((v for v in past if v["name"].lower() == name.lower()), None)
    if same:
        return same
    limit = session.ws.cfg.agent.checks.same_meaning
    near, overlap = nearest_meaning(f"{name} {description}", past)
    return near if near is not None and limit is not None and overlap >= limit else None


def _screen(session: Session, entry: dict[str, Any], name: str, values: Any,
            complexity: dict[str, Any] | None, read: list[str]) -> dict[str, str]:
    """Model mode: the checks on the built values - constant, C1, C2 - then the
    screen's fit - verified when its gains clear the run's screening metrics. A
    feature with one value (or none) on every screen row fails the constant check,
    with what the columns it read hold (returned)."""
    ws, p = session.ws, session.params
    if (empty := _empty(values, read, len(ws.screen))):
        entry["reason"] = empty               # a fit on it would say +0.0000, and nothing why
        entry["checks"]["constant"] = True
        # What the columns it reads hold: a threshold no row reaches shows here.
        return _inputs(session, (complexity or {}).get("input_columns") or [], read)
    entry["checks"]["constant"] = False
    measured, failed = model_checks(ws.screener, values, ws.cfg.agent.checks)
    entry["checks"].update(measured)
    if failed:
        entry["reason"] = failed
        return {}
    entry["checks"]["passed"] = True
    screened = ws.screener.evaluate_values(name, values)
    entry.update(delta=screened.delta, base_score=screened.base_score,
                 candidate_score=screened.candidate_score,
                 capture_gain=screened.extras.get("capture_delta"))
    entry["gains"] = _gains(screened, p.screen_metrics) if screened.ok else {}
    entry["reason"] = (screened.error or "screen failed") if not screened.ok \
        else _below_gates(session, entry, p)
    entry["verified"] = screened.ok and not entry["reason"]
    return {}


def _ran(entry: dict[str, Any], values: Any) -> None:
    """No-model mode: nothing to screen against - a feature whose script ran and gave
    the cases values is verified; the checks are the code's."""
    present = pd.Series(values).dropna()
    entry["checks"]["passed"] = not present.empty
    entry["verified"] = not present.empty
    entry["reason"] = "" if not present.empty else f"{_EMPTY} - no case got a value"
    if present.nunique() == 1:
        entry["note"] = f"every case has the same value ({present.iloc[0]!r})"


def _simpler(session: Session, counts: dict[str, Any], cap: str, summarised: list[str]) -> list[str]:
    """How to bring a feature under the cap - one step per count that is over."""
    from agent.complexity import LIMITS

    most, steps = LIMITS[cap], []
    if counts["depth"] > most["depth"]:
        rolled = [a for a in summarised if session.aggregates[a].get("period") != "transaction"]
        steps.append(
            (f"It rolls {', '.join(f'`{a}`' for a in rolled)} (one row per period) up again - "
             if rolled else "It groups events twice - ")
            + "define a per-transaction aggregate instead, define_aggregate(period=\"transaction\", "
              "window_days=<the window>), whose code does the grouping and sums, and map one of its "
              "columns onto base.")
    if counts["operators"] > most["operators"]:
        steps.append(f"Keep the build to {most['operators']} operations: move the arithmetic "
                     "into the aggregate's code, which is not counted.")
    if counts["inputs"] > most["inputs"]:
        steps.append(f"Read at most {most['inputs']} data columns.")
    if counts["time_windows"] > most["time_windows"]:
        steps.append(f"Use at most {most['time_windows']} time window(s) - one comparison of "
                     "windows is a feature of its own under a looser cap.")
    steps.append("If the idea cannot be written so, move to another idea.")
    return steps


def _complexity(session: Session, code: str, used: list[str],
                summarised: list[str]) -> dict[str, Any] | None:
    """The construction counts of a feature (agent.complexity). The columns it could
    read come from the data: base columns, each source's file, each aggregate's
    output. A count that cannot be made is None - never a refusal, even under a cap."""
    ws = session.ws
    try:
        columns, placing = list(ws.base_features), [ws.id_col]
        for source in used:
            columns += ws.source_columns(source)
            if (time_column := linkage_time_column(ws.linkage_code(source) or "")):
                placing.append(time_column)
        specs = {name: session.aggregates[name] for name in summarised}
        for spec in specs.values():
            if spec.get("time_column"):
                placing.append(spec["time_column"])
            columns += _schema(str(spec["path"]))
        return construction(code, columns, sources=used, aggregates=specs, placing=placing)
    except Exception:                                # noqa: BLE001 - a count, not a check
        log.warning("complexity count failed for a feature script", exc_info=True)
        return None


def _built(entry: dict[str, Any]) -> bool:
    """Whether a ledger entry built a feature - a failed script or a wrong shape did not."""
    return not re.match(r"script failed|build\(\) returned", str(entry.get("reason") or ""))


def _seen_before(session: Session, name: str, description: str, code: str,
                 differs: str) -> tuple[str | None, str]:
    """C0 before the script runs, against earlier features and the model history:
    the refusal (the same code; or the same meaning with no word on what differs) -
    or None - and, either way, what it found, for the board."""
    # A script that failed made no feature: there is nothing to have seen.
    earlier = [e for e in earlier_features(session)
               if not re.match(r"script failed|build\(\) returned", str(e.get("reason") or ""))]
    past = [{"name": v["variable"], "description": v["description"], **v}
            for v in history_of(session.ws)["variables"]]
    found = []
    if (twin := _history_twin(name, description, past, session)):
        status = twin.get("status") or "used"
        why = f" ({twin['why']})" if twin.get("why") else ""
        if not differs.strip():
            return (f"it reads like `{twin['name']}` of the model's {twin.get('generation') or 'history'} "
                    f"- {status}{why}. Say in `differs` what this one measures or fixes that it did "
                    "not, or propose something else."), ""
        found.append(f"like `{twin['name']}` of the model's {twin.get('generation') or 'history'} "
                     f"({status})")
    mine = code_fingerprint(code, name)
    if mine:
        same = next((e for e in earlier if code_fingerprint(e.get("code") or "", e["name"]) == mine), None)
        if same:
            where = "this run" if same["run_id"] == session.run_id else f"run {same['run_id']}"
            return (f"the same code as `{same['name']}` from {where} - only the names differ. "
                    "Propose something that computes another thing."), ""
    limit = session.ws.cfg.agent.checks.same_meaning
    near, overlap = nearest_meaning(f"{name} {description}", earlier) if earlier else (None, 0.0)
    if near is not None and limit is not None and overlap >= limit:
        where = "this run" if near["run_id"] == session.run_id else f"run {near['run_id']}"
        if not differs.strip():
            return (f"it reads much like `{near['name']}` from {where} ({near.get('description', '')[:120]!r}, "
                    f"overlap {overlap:.2f}). Say in `differs` what this one measures that it does "
                    "not - another window, ratio, source or population - or propose something else."), ""
        found.append(f"like `{near['name']}` ({where}, overlap {overlap:.2f})")
    if found:
        return None, "; ".join(found) + " - differs, as it says"
    return None, (f"new - closest `{near['name']}`, overlap {overlap:.2f}" if near is not None
                  else "new - nothing earlier")


_EMPTY = "no screen row has a value"


def _empty(values: Any, read: list[str], rows: int) -> str:
    """The constant check: why a feature cannot be measured, when it has no value or
    one value on every screen row - most often a mistake (a window, a key or a
    threshold no row meets); at best a condition too rare to tell anything."""
    present = pd.Series(values).dropna()
    if present.empty:
        what = _EMPTY
    elif present.nunique() == 1:
        what = f"every screen row has the same value ({present.iloc[0]!r})"
    else:
        return ""
    return (f"{what} - the constant check: nothing to measure on the {rows:,} screen rows "
            f"(what it flags meets fewer than 1 in {rows:,} of them). Not verified. If most "
            "customers should have a value, it is a mistake: `inputs` shows what the columns "
            "it reads hold (a threshold no row reaches)"
            + (f", or probe what {', '.join(read)} gives the screen ids (rows, keys, dates "
               "against as_of) and what the script keeps of it." if read else ".")
            + (" No value at all is most often one of two slips: a Series indexed by the id "
               "put into a frame with a plain index (map it by the id instead), or a window "
               "over more of a customer's base rows than base holds (the brief says how "
               "many - read a source for a history)." if present.empty else ""))


def _inputs(session: Session, columns: list[str], read: list[str]) -> dict[str, str]:
    """The columns a feature read, in numbers - from base and from each source or
    aggregate it read - so a condition no row meets shows as such: "n_payments:
    1 to 2, median 1" against a script that asks for 3 or more."""
    ws = session.ws
    frames = {"base": ws.screen}
    for name in read:
        path = session.linked.get(name) or session.aggregates.get(name, {}).get("path")
        if path:
            frames[name] = path
    out: dict[str, str] = {}
    for column in columns[:8]:
        for name, frame in frames.items():
            try:
                if isinstance(frame, str):
                    series = pd.read_parquet(frame, columns=[column])[column]
                elif column in frame.columns:
                    series = frame[column]
                else:
                    continue
            except Exception:                     # noqa: BLE001 - not in this one
                continue
            out[f"{name}.{column}"] = _describe_values(series)
            break
    return out


def _describe_values(series: pd.Series) -> str:
    present = series.dropna()
    missing = f", {1 - len(present) / max(len(series), 1):.0%} missing" if len(present) < len(series) else ""
    if present.empty:
        return "always missing"
    if pd.api.types.is_bool_dtype(present) or not pd.api.types.is_numeric_dtype(present):
        top = present.astype(str).value_counts().head(5)
        return (f"{present.nunique():,} values; most common: "
                + ", ".join(f"{v} ({n / len(present):.0%})" for v, n in top.items()) + missing)
    q = present.quantile([0.1, 0.5, 0.9])
    return (f"{present.min():.4g} to {present.max():.4g}; 10%/50%/90%: "
            f"{q[0.1]:.4g} / {q[0.5]:.4g} / {q[0.9]:.4g}; zero in {(present == 0).mean():.0%}{missing}")


def _empty_reason(entry: dict[str, Any]) -> bool:
    reason = str(entry.get("reason") or "")
    return reason.startswith(_EMPTY) or reason.startswith("every screen row has the same value")


def lessons(ledger: list[dict[str, Any]]) -> list[str]:
    """What the run's failures have in common, in words - a pattern repeated
    across attempts is easy to miss one reply at a time. Only patterns in what
    was measured: a failed script is fixed once (the probe gate sees to it), and
    repeating it as a lesson would keep a solved problem in view."""
    redundant = Counter(m.group(1) or m.group(2) for e in ledger
                        if (m := re.search(r"against the existing column '([^']+)'"
                                           r"|with the model column `([^`]+)`", e.get("reason") or "")))
    below = sum(1 for e in ledger if "is not above" in str(e.get("reason", "")))
    out = [f"{n} features were redundant with `{col}` - a ratio, difference or rescaling of it "
           "re-derives it; build on other columns" for col, n in redundant.items() if n >= 2]
    if below >= 3:
        out.append(f"{below} features did not beat base - change the signal, not the window")
    return out


def _frames(session: Session, used: list[str]) -> dict[str, list[str]]:
    """The columns a feature script was given: `base`, and each source it read."""
    import pyarrow.dataset as ds

    ws = session.ws
    out = {"base": [ws.id_col, *ws.base_features[:60]]
                   + ([f"... {len(ws.base_features) - 60} more"] if len(ws.base_features) > 60 else [])}
    for source in used:
        path = session.linked.get(source) or session.aggregates.get(source, {}).get("path")
        if path:
            out[f"sources[{source!r}]"] = _schema(path) if is_parts(path) \
                else ds.dataset(path).schema.names
    return out


def _gains(screened: Any, chosen: dict[str, float]) -> dict[str, float | None]:
    """Each chosen metric's gain on the screen - for an error, its fall."""
    from validation.plugins import improvement

    out: dict[str, float | None] = {}
    for name in chosen:
        if name == "adj_gini":
            gain = screened.delta
        else:
            base, cand = (screened.extras.get(f"{name}_base"), screened.extras.get(f"{name}_candidate"))
            gain = None if base is None or cand is None else improvement(name, base, cand)
        out[name] = None if gain is None or gain != gain else float(gain)    # NaN: no value
    return out


def _below_gates(session: Any, entry: dict[str, Any], p: Any) -> str:
    """The analyst's gates, in words, for the first one the feature misses."""
    from agent.session import metric_label

    for name, least in p.screen_metrics.items():
        gain = entry["gains"].get(name)
        if gain is None or gain <= least:
            shown = "n/a" if gain is None else f"{gain:+.4f}"
            return f"{metric_label(session.ws, name)} gain {shown} is not above {least:+.4f}"
    return ""
