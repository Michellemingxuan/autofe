"""Segmentation results: how evaluated features do within parts of test / OOT.

An evaluation keeps every model's score on each test row (``predictions.parquet``
in its folder, by id). A segment is a set of those rows, cut by a column of the
test data:

    a segment is a list of conditions on columns of the test data - a numeric range,
    a value, the rest of a column's values, or a missing one - all of which hold

The page builds them as a tree: a column cut at points (or by its values), and any of
those segments split again by a second column ("a < 0.08 · b < 0.1", "a < 0.08 · b
0.1 – 0.5", "a < 0.08 · b ≥ 0.5", "a ≥ 0.08"). Rows no segment holds are a row of
their own.
Feature by feature: each picked feature (base + it, or a combination) by its latest
evaluation that kept its scores; within each segment it is scored on the use case's
metrics - those of the Metrics page: Gini, capture rate at each share, accuracy and
the metrics measured beside them (validation.stages.analysis.extra_metrics) - with its gain over the base of its own evaluation (for an
error or a deviation, its fall). The whole of test is the first row.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agent.events import finite
from agent.workspace import Workspace

__all__ = ["PREDICTIONS", "save_predictions", "segment_columns", "segment_features", "segments"]

PREDICTIONS = "predictions.parquet"
MAX_CATEGORIES = 20          # a column's largest values, each a segment; the rest "other"
MIN_ROWS = 50                # fewer rows than this in a segment: its figures are marked thin
REST = "Not in any segment"  # the rows no segment holds - missing values, say


def save_predictions(folder: Path, frame: pd.DataFrame, id_col: str, target: str,
                     models: list[Any], split: str = "test") -> Path | None:
    """Every model's score on each row of a split, by id - what segments are cut from."""
    if frame is None or frame.empty or id_col not in frame.columns:
        return None
    out = pd.DataFrame({id_col: frame[id_col].astype(str).to_numpy(),
                        "_target": pd.to_numeric(frame[target], errors="coerce").to_numpy()})
    for m in models:
        scores = (getattr(m, "predictions", None) or {}).get(split)
        if getattr(m, "error", None) or scores is None or len(scores) != len(out):
            continue
        out[m.name] = np.asarray(scores, dtype="float32")
    if out.shape[1] <= 2:
        return None
    path = Path(folder) / PREDICTIONS
    out.to_parquet(path, index=False)
    return path


def _test_frame(ws: Workspace, columns: list[str]) -> pd.DataFrame:
    """Columns of the test data, by id."""
    path = ws.cfg.data.paths.get("test")
    if not path:
        raise ValueError("no test split in data.paths")
    want = [ws.id_col, *[c for c in columns if c != ws.id_col]]
    frame = (pd.read_csv(path, usecols=lambda c: c in want) if str(path).endswith(".csv")
             else pd.read_parquet(path, columns=want))
    frame[ws.id_col] = frame[ws.id_col].astype(str)
    return frame.drop_duplicates(ws.id_col)


def segment_columns(ws: Workspace) -> list[dict[str, Any]]:
    """The test data's columns to cut by: each with its kind, and for a numeric one
    its range and quartiles (to place cut points), for a categorical one its values."""
    path = ws.cfg.data.paths.get("test")
    if not path:
        return []
    head = (pd.read_csv(path, nrows=20000) if str(path).endswith(".csv")
            else pd.read_parquet(path).head(20000))
    skip = {ws.id_col, ws.target, *(ws.cfg.data.id_cols or [])}
    out = []
    for c in head.columns:
        if c in skip:
            continue
        v = head[c]
        if pd.api.types.is_numeric_dtype(v) and v.nunique(dropna=True) > MAX_CATEGORIES:
            q = v.dropna().quantile([0, .25, .5, .75, 1]).tolist()
            out.append({"name": c, "kind": "numeric", "quartiles": [float(x) for x in q]})
        else:
            counts = v.astype(str).where(v.notna(), "(missing)").value_counts()
            out.append({"name": c, "kind": "categorical", "values": counts.index[:MAX_CATEGORIES].tolist(),
                        "n_values": int(counts.size)})
    return out


def _mask(frame: pd.DataFrame, cond: dict[str, Any]) -> pd.Series:
    """The rows one condition holds for:

        {column, lo?, hi?}     a numeric range - lo inclusive, hi exclusive, either open
        {column, eq}           one value
        {column, not_in: [..]} any value but these (the rest of a column's values)
        {column, missing}      no value
    """
    v = frame[cond["column"]]
    if cond.get("missing"):
        return v.isna()
    if "eq" in cond:
        return v.notna() & (v.astype(str) == str(cond["eq"]))
    if "not_in" in cond:
        return v.notna() & ~v.astype(str).isin([str(x) for x in cond["not_in"]])
    x = pd.to_numeric(v, errors="coerce")
    m = x.notna()
    if cond.get("lo") is not None:
        m &= x >= float(cond["lo"])
    if cond.get("hi") is not None:
        m &= x < float(cond["hi"])
    return m


def metric_names(cfg: Any) -> list[str]:
    """What a segment is measured on - what the Metrics page measures: Gini, capture
    rate at each share (analysis.capture_rate_percents), accuracy, and the metrics
    measured beside them (analysis.metrics, else the family's or the task's)."""
    from validation.stages.analysis import extra_metrics

    shares = sorted(set(cfg.analysis.capture_rate_percents or [cfg.discovery.capture_percent]), reverse=True)
    return ["adj_gini", *[f"capture@{s:g}" for s in shares], *extra_metrics(cfg)]


def _label(name: str) -> str:
    from validation import plugins

    if name == "adj_gini":
        return "Gini"
    if name.startswith("capture@"):
        return f"Capture {float(name[8:]) * 100:g}%"
    e = plugins.METRICS.get(name)
    return e.label if e else name


def _better_high(name: str) -> bool:
    from validation import plugins

    if name == "adj_gini" or name.startswith("capture@"):
        return True
    return bool(getattr(plugins.METRICS.get(name), "higher_is_better", True))


def _measure(frame: pd.DataFrame, pred: str, metrics: list[str]) -> dict[str, float | None]:
    from validation import plugins
    from validation.metrics import calc_adj_gini, capture_rate

    out: dict[str, float | None] = {}
    for name in metrics:
        try:
            if name == "adj_gini":
                v = calc_adj_gini(frame, "_target", pred)
            elif name.startswith("capture@"):
                v = capture_rate(frame, "_target", pred, float(name[8:]))
            else:
                v = plugins.METRICS[name].fn(frame, "_target", pred)
            v = float(v)
            out[name] = v if math.isfinite(v) else None
        except Exception:  # noqa: BLE001 - a metric that cannot be made on a segment
            out[name] = None
    return out


def segment_features(ws: Workspace) -> list[dict[str, Any]]:
    """The evaluated features (and combinations) Segmentation can cut - each by its
    latest evaluation that kept its scores."""
    from agent.evaluate import evaluation_results

    root = Path(ws.cfg.agent.run_dir) / "evaluations"
    seen: set[str] = set()
    out = []
    for r in evaluation_results(ws):                   # newest first
        ident = (f"f:{r.get('key') or r['name']}" if r["kind"] == "feature"
                 else f"c:{r['name']}:{','.join(sorted(r['members']))}")
        if ident in seen or not r.get("trained", True) or not (root / r["eval_id"] / PREDICTIONS).exists():
            continue
        seen.add(ident)
        out.append({"id": f"{r['eval_id']}:{r['variant']}", "eval_id": r["eval_id"],
                    "variant": r["variant"], "name": r["name"], "kind": r["kind"],
                    "members": r["members"], "description": r.get("description", ""),
                    "direction": r.get("direction", ""), "verdict": r.get("verdict"),
                    "gini_gain": r.get("gini_gain"), "evaluated": r["evaluated"]})
    return out


def _cases_row(ws: Workspace, picks: list[str], metrics: list[str]) -> dict[str, Any] | None:
    """The target cases as one more row, from each evaluation's inference (its scores
    on every case row, agent.infer) - each case at its last row. With an outcome in
    the cases' rows, every metric; without one (the cases are the positives), each
    capture rate becomes the share of cases flagged - past the model's own cutoff
    for that top share of test - and the others are not measured. None when no
    picked feature's evaluation has been run on the cases."""
    from agent.events import read_events
    from agent.evaluate import share_key
    from validation import plugins

    root = Path(ws.cfg.agent.run_dir)
    scored: dict[str, tuple[pd.DataFrame, dict[str, dict[str, float]]]] = {}
    for eval_id in dict.fromkeys(p.partition(":")[0] for p in picks):
        path = root / "inferences" / eval_id / "scores.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        last = frame.sort_values(["_case", "_t"]).groupby("_case").tail(1)
        done = next((e for e in reversed(read_events(root / "evaluations" / eval_id / "events.jsonl"))
                     if e["event"] == "eval_done"), {})
        scored[eval_id] = (last, done.get("score_cutoffs") or {})
    if not scored:
        return None
    target = ws.target
    labelled = lambda f: target in f.columns and f[target].nunique() == 2   # noqa: E731

    def measure(eval_id: str, model: str) -> dict[str, float | None]:
        if eval_id not in scored or f"score__{model}" not in scored[eval_id][0].columns:
            return {m: None for m in metrics}
        last, cutoffs = scored[eval_id]
        if labelled(last):
            return _measure(last.assign(_target=last[target]), f"score__{model}", metrics)
        out: dict[str, float | None] = {}
        for m in metrics:
            cut = (cutoffs.get(model) or {}).get(share_key(float(m[8:]))) if m.startswith("capture@") else None
            out[m] = None if cut is None else float((last[f"score__{model}"] >= cut).mean())
        return out

    first = next(iter(scored))
    last = scored[first][0]
    base = measure(first, "base")
    row = {"label": "Target cases", "cases": True, "labelled": labelled(last),
           "n": int(len(last)), "target_mean": float(last[target].mean()) if labelled(last) else None,
           "thin": len(last) < MIN_ROWS and labelled(last), "base": base, "features": {}}
    for pick in picks:
        eval_id, _, variant = pick.partition(":")
        own_base, values = measure(eval_id, "base"), measure(eval_id, variant)
        row["features"][pick] = {
            m: {"value": values[m],
                "gain": (None if values[m] is None or own_base[m] is None
                         else plugins.improvement(m, own_base[m], values[m]))}
            for m in metrics}
    return row


def segments(ws: Workspace, picks: list[str], defs: list[dict[str, Any]]) -> dict[str, Any]:
    """Features within segments of test. ``defs`` are the segments, in order: each a
    ``label`` and its ``conditions`` (all must hold; see _mask) - so a segment may be
    cut by one column and only some of them split again by another ("a < 0.08 · b <
    0.1", ..., "a ≥ 0.08"). Rows in none of them are a row of their own. ``picks`` are
    ``<eval_id>:<variant>``: each feature measured against the base of its own
    evaluation, on the Metrics page's metrics."""
    from validation import plugins
    from validation.config import PROJECT_ROOT

    if not picks:
        raise ValueError("pick at least one evaluated feature")
    defs = [d for d in defs if d.get("conditions")]
    if not defs:
        raise ValueError("define a segment: choose a column to cut by")
    plugins.load(ws.cfg.plugins, PROJECT_ROOT)
    metrics = metric_names(ws.cfg)
    columns = list(dict.fromkeys(c["column"] for d in defs for c in d["conditions"]))
    data = _test_frame(ws, columns)
    if (absent := [c for c in columns if c not in data.columns]):
        raise ValueError(f"the test data has no column {absent[0]!r}")

    frames: dict[str, pd.DataFrame] = {}             # each evaluation's scores, by segment
    for pick in picks:
        eval_id, _, variant = pick.partition(":")
        if eval_id not in frames:
            path = Path(ws.cfg.agent.run_dir) / "evaluations" / eval_id / PREDICTIONS
            if not path.exists():
                raise ValueError(f"evaluation {eval_id} kept no scores - evaluations from before "
                                 "segmentation was added did not; evaluate the feature again")
            scores = pd.read_parquet(path)
            scores[ws.id_col] = scores[ws.id_col].astype(str)
            frame = scores.merge(data, on=ws.id_col, how="left")
            frame["_segment"] = None
            for d in defs:                              # the first segment a row meets is its own
                hit = frame["_segment"].isna()
                for cond in d["conditions"]:
                    hit &= _mask(frame, cond)
                frame.loc[hit, "_segment"] = d["label"]
            frame["_segment"] = frame["_segment"].fillna(REST)
            frames[eval_id] = frame
        if variant not in frames[eval_id].columns:
            raise ValueError(f"{pick}: no such model in that evaluation's scores")

    first = frames[picks[0].partition(":")[0]]
    labels = ["All of test", *[d["label"] for d in defs],
              *([REST] if (first["_segment"] == REST).any() else [])]
    part = lambda frame, label: frame if label == "All of test" else frame[frame["_segment"] == label]  # noqa: E731

    bases = {e: {label: _measure(part(f, label), "base", metrics) for label in labels}
             for e, f in frames.items()}
    rows = []
    for label in labels:
        here = part(first, label)
        row = {"label": label, "n": int(len(here)),
               "target_mean": float(here["_target"].mean()) if len(here) else None,
               "thin": len(here) < MIN_ROWS or here["_target"].nunique() < 2,
               "base": bases[picks[0].partition(":")[0]][label], "features": {}}
        for pick in picks:
            eval_id, _, variant = pick.partition(":")
            base, values = bases[eval_id][label], _measure(part(frames[eval_id], label), variant, metrics)
            row["features"][pick] = {
                m: {"value": values[m],
                    # its improvement - for an error or a deviation, its fall
                    "gain": (None if values[m] is None or base[m] is None
                             else plugins.improvement(m, base[m], values[m]))}
                for m in metrics}
        rows.append(row)
    if (cases := _cases_row(ws, picks, metrics)) is not None:
        rows.append(cases)

    return finite({
        "columns": columns, "picks": picks, "evaluations": len(frames),
        "metrics": [{"name": m, "label": _label(m), "higher_is_better": _better_high(m)} for m in metrics],
        "segments": rows, "min_rows": MIN_ROWS,
    })
