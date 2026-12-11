"""Comparison (the analysis once called Preliminary results; agent.analyses): does a
feature of the pool tell the target cases from the rest,
and does it react as their event nears - where the scores they already carry did not?

Feature by feature, before any evaluation - the features picked from the pool:

    positive   the target cases (``target_cases``): every row of each case, the
               feature computed on their histories as the evaluation would (its
               linkage, aggregates and script - kept per feature until its code or
               the cases' files change), beside the scores they carry
               (``target_cases.compare``: cdss, tsr ...)
    negative   non-cases of the screen sample - customers that are not a target
               case (binary: whose rows are all target 0), as many as there are
               cases (paired: 24 cases, 24 non-cases), with the values the screen
               computed. A customer and a date are read back out of the model id
               (``id_template``), so a non-case has rows over time too.

Beside the features, any column of the dataset to compare with (a score the model
data already carries - credit_loss_prob, say): chosen on the page, by default
``target_cases.compare``; the cases' own rows give its values for the positives,
the screen files for the negatives.

* **Statistics** per series (each feature, each comparison score): every registered
  group statistic (validation.statistics, and a use case's own) of the cases at
  their last row before the event against the non-cases at their last row.
* **Curves**: each series over the days before the event (``event_column``, or each
  case's last row; a non-case lines up on its last row), in bins - each group's
  median and quartiles per bin. ``normalised`` puts a series in the negatives'
  standard deviations from their mean, so a feature and a score read on one axis.
* **Timelines**: single cases and single non-cases, to set one beside the other.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from agent.evaluate import feature_pool
from agent.events import EventLog, finite, run_logged
from agent.infer import case_materials, features_on_cases, parse_ids, read_cases
from agent.modes import NO_MODEL
from agent.workspace import Workspace

__all__ = ["preliminary"]

MAX_TIMELINES = 200             # single cases (and non-cases) returned for the two-case view


def _series(values: pd.Series) -> dict[str, float]:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(v.median()),
            "q25": float(v.quantile(.25)), "q75": float(v.quantile(.75)),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def _columns(chosen: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each chosen feature by the name it shows under - its own, or with its run
    when two runs made features of one name."""
    names = [f["name"] for f in chosen]
    return {(f["name"] if names.count(f["name"]) == 1 else f"{f['name']}@{f['run_id']}"): f
            for f in chosen}


def _mtime(path: str | None) -> float | None:
    return Path(path).stat().st_mtime if path and Path(path).exists() else None


def _fingerprint(f: dict[str, Any], materials: dict[str, Any]) -> str:
    """What a feature's values on the cases depend on: its code, its linkage and
    aggregates, and the cases' files as they are now."""
    used = {*(f.get("sources") or []), *(a["source"] for a in (f.get("aggregates") or {}).values())}
    sources = {n: [s["path"], _mtime(s["path"])] for n, s in materials["sources"].items() if n in used}
    payload = {"code": f["code"], "engine": f.get("engine"), "linkage": f.get("linkage"),
               "aggregates": f.get("aggregates"), "rows": [materials["rows_path"],
                                                           _mtime(materials["rows_path"])],
               "sources": sources}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _on_cases(ws: Workspace, columns: dict[str, dict[str, Any]], rows: pd.DataFrame,
              materials: dict[str, Any]) -> pd.DataFrame:
    """The chosen features on the cases' rows: kept per feature, computed when new
    or changed since."""
    folder = Path(ws.cfg.agent.run_dir) / "preliminary"
    out = rows[[ws.id_col]].copy()
    todo: dict[str, dict[str, Any]] = {}
    for column, f in columns.items():
        path = folder / "cases" / f"{f['run_id']}__{f['name']}.parquet"
        stamp = _fingerprint(f, materials)
        if path.exists() and path.with_suffix(".json").exists() and \
                json.loads(path.with_suffix(".json").read_text()).get("fingerprint") == stamp:
            kept = pd.read_parquet(path).set_index(ws.id_col)["value"]
            out[column] = out[ws.id_col].astype(str).map(kept)
        else:
            todo[column] = {**f, "column": column, "_path": path, "_stamp": stamp}
    if not todo:
        return out
    log = EventLog(folder / "log", "preliminary")
    agent = ws.cfg.agent
    base_path = folder / "cases_base.parquet"

    def run(code: str, mode: str, **kwargs: Any):
        return run_logged(log, code, mode, id_col=ws.id_col, base_path=base_path,
                          timeout_s=agent.timeouts.eval_s, spark_conf=agent.spark_conf, **kwargs)

    new = features_on_cases(ws, rows, materials, todo, base_path, run=run, emit=log.emit)
    for column, f in todo.items():
        f["_path"].parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({ws.id_col: new[ws.id_col].astype(str), "value": pd.to_numeric(
            new[column], errors="coerce")}).to_parquet(f["_path"], index=False)
        f["_path"].with_suffix(".json").write_text(json.dumps({"fingerprint": f["_stamp"],
                                                               "key": f["key"]}))
        out[column] = new[column].to_numpy()
    return out


def _screen_columns(ws: Workspace, names: list[str]) -> pd.DataFrame:
    """Columns of the screen files beyond what the workspace keeps (the comparison
    scores), by id - those the files have."""
    parts = []
    for path in ws.cfg.discovery.screen_paths.values():
        if path.endswith(".csv"):
            have = [c for c in pd.read_csv(path, nrows=0).columns if c in names]
            parts.append(pd.read_csv(path, usecols=[ws.id_col, *have]))
        else:
            import pyarrow.parquet as pq

            have = [c for c in pq.read_schema(path).names if c in names]
            parts.append(pd.read_parquet(path, columns=[ws.id_col, *have]))
    frame = pd.concat(parts, ignore_index=True)
    frame[ws.id_col] = frame[ws.id_col].astype(str)
    return frame.drop_duplicates(ws.id_col).set_index(ws.id_col)


def _from_cases_file(ws: Workspace, cases: pd.DataFrame, notes: list[str],
                     seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """With no model data (data.no_model): the positive cases and the negative ones,
    both from the cases' file - a case whose target is 1 on any row is positive, one
    whose rows are all 0 negative; as many negatives as positives, drawn by ``seed``.
    A file with no target column: the cases alone."""
    target = ws.target
    if cases.empty or target not in cases.columns:
        notes.append(f"the cases' file has no `{target}` column: the cases alone - give it one "
                     "(1 a positive case, 0 a negative) to set them against each other")
        return cases, cases.iloc[0:0]
    hit = pd.to_numeric(cases[target], errors="coerce").groupby(cases["_case"]).transform("max")
    positive, negative = cases[hit.fillna(0) > 0], cases[hit.fillna(0) <= 0]
    n = int(positive["_case"].nunique())
    customers = negative["_case"].drop_duplicates()
    if n and len(customers) > n:
        drawn = customers.sample(n=min(len(customers), n * 5), random_state=seed)
        rows = negative[negative["_case"].isin(set(drawn))].groupby("_case").size()
        keep = rows.sort_values(ascending=False, kind="stable").index[:n]
        negative = negative[negative["_case"].isin(set(keep))]
    return positive, negative


def compare_choices(ws: Workspace, cases: pd.DataFrame) -> list[str]:
    """The numeric columns of the dataset a feature may be compared with: in the
    screen files (the negatives' values) and in the cases' rows (the positives') -
    with no model data, the cases' own columns."""
    skip = {ws.id_col, ws.target, *(ws.cfg.data.id_cols or [])}
    if ws.mode is NO_MODEL:           # the cases' columns - not the parts of their id
        return [c for c in ws.base_features if c in cases.columns]
    numeric: list[str] = []
    for path in ws.cfg.discovery.screen_paths.values():
        head = (pd.read_csv(path, nrows=200) if path.endswith(".csv")
                else pd.read_parquet(path).head(200))
        numeric += [c for c in head.columns if pd.api.types.is_numeric_dtype(head[c])]
    skip = {ws.id_col, ws.target, *(ws.cfg.data.id_cols or [])}
    have = set(cases.columns) if not cases.empty else None
    return [c for c in dict.fromkeys(numeric)
            if c not in skip and not c.startswith("_") and (have is None or c in have)]


def _negatives(ws: Workspace, columns: dict[str, dict[str, Any]], compare: list[str],
               cases: set[str], notes: list[str], n: int, seed: int = 0) -> pd.DataFrame:
    """Non-cases of the screen sample, their rows with a customer and a time read out
    of the id, and the values the screen computed."""
    tc = ws.cfg.discovery.additional_data.target_cases
    frame = ws.screen[[ws.id_col, ws.target]].copy()
    frame[ws.id_col] = frame[ws.id_col].astype(str)
    parts = parse_ids(frame[ws.id_col], tc.id_template) if tc.id_template else None
    if parts is None:
        notes.append("the model ids do not have the id template's form: each non-case is one row, "
                     "with no time - no curve for the negatives")
        frame["_case"], frame["_time"] = frame[ws.id_col], pd.NaT
    else:
        frame = frame.join(parts)
    frame = frame[~frame["_case"].isin(cases)]
    if ws.cfg.model.task == "binary":
        hit = frame.groupby("_case")[ws.target].transform("max")
        frame = frame[hit.fillna(0) == 0]
    # As many as the cases - paired one to one - those with the longest history first
    # among a random draw, so a pair sets a case beside a non-case with rows over time.
    customers = frame["_case"].drop_duplicates()
    if n > 0 and len(customers) > n:
        drawn = customers.sample(n=min(len(customers), n * 5), random_state=seed)
        rows = frame[frame["_case"].isin(set(drawn))].groupby("_case").size()
        customers = rows.sort_values(ascending=False, kind="stable").index[:n].to_series()
        frame = frame[frame["_case"].isin(set(customers))]
    root = Path(ws.cfg.agent.run_dir)
    for column, f in columns.items():
        path = root / f["run_id"] / "values" / f"{f['name']}.parquet"
        if not path.exists():
            notes.append(f"{column}: the screen's values are not kept - no negatives for it")
            continue
        kept = pd.read_parquet(path)
        frame[column] = frame[ws.id_col].map(kept.set_index(kept[ws.id_col].astype(str))["value"])
    if compare:
        scores = _screen_columns(ws, compare)
        for c in compare:
            if c in scores.columns:
                frame[c] = frame[ws.id_col].map(scores[c])
    return frame


def _days(frame: pd.DataFrame, event: pd.Series | None, window: int) -> pd.DataFrame:
    """Each row's days before its case's event - or its case's last row."""
    if frame.empty:
        return frame.assign(_days=pd.Series(dtype=float))
    time = pd.to_datetime(frame["_time"], errors="coerce")
    if event is None:
        event = time.groupby(frame["_case"]).transform("max")
    days = (event - time).dt.days
    if days.isna().all():
        days = pd.Series(0, index=frame.index)          # no time: every row at the end
    frame = frame.assign(_days=days)
    return frame[frame["_days"].between(0, window)]


def _curve(frame: pd.DataFrame, s: str, bin_days: int, ref: dict[str, float]) -> list[dict[str, Any]]:
    if frame.empty or s not in frame.columns:
        return []
    values = pd.to_numeric(frame[s], errors="coerce")
    scale = ref.get("std") or None
    rows = []
    for b, group in values.groupby((frame["_days"] // bin_days) * bin_days):
        one = _series(group)
        if not one["n"]:
            continue
        one["days"] = int(b)
        if scale and "mean" in ref:
            for k, q in (("z", "median"), ("z25", "q25"), ("z75", "q75")):
                one[k] = (one[q] - ref["mean"]) / scale
        rows.append(one)
    return sorted(rows, key=lambda r: -r["days"])


def _timelines(frame: pd.DataFrame, series: list[str], most_rows: bool) -> dict[str, list[dict[str, Any]]]:
    if frame.empty:
        return {}
    groups = frame.groupby("_case")
    order = (groups.size().sort_values(ascending=False, kind="stable").index if most_rows
             else sorted(groups.groups))
    out = {}
    for case in list(order)[:MAX_TIMELINES]:
        group = groups.get_group(case).sort_values("_days", ascending=False)
        out[str(case)] = [{"days": int(r["_days"]), **{s: (None if pd.isna(r[s]) else float(r[s]))
                                                       for s in series if s in group.columns}}
                          for r in group.to_dict("records")]
    return out


def preliminary(ws: Workspace, keys: list[str], bin_days: int = 30, window: int = 365,
                compare: list[str] | None = None, seed: int = 0) -> dict[str, Any]:
    from validation import plugins
    from validation.config import PROJECT_ROOT
    from validation.statistics import compare as compare_groups

    plugins.load(ws.cfg.plugins, PROJECT_ROOT)
    pool = {f["key"]: f for f in feature_pool(ws)}
    unknown = [k for k in keys if k not in pool]
    if unknown:
        raise ValueError(f"not in the feature pool: {', '.join(unknown)}")
    columns = _columns([pool[k] for k in dict.fromkeys(keys)])
    tc = ws.cfg.discovery.additional_data.target_cases
    compare = [c for c in (tc.compare if compare is None else compare) if c not in columns]
    notes: list[str] = []

    # The cases, the features computed on them.
    cases = pd.DataFrame(columns=["_case", "_time"])
    materials = case_materials(ws)
    if materials["error"]:
        notes.append(f"no target cases: {materials['error']}")
    else:
        try:
            rows = read_cases(ws, materials)
        except Exception as error:  # noqa: BLE001 - shown on the page
            notes.append(f"the target cases could not be read: {type(error).__name__}: {error}")
            rows = cases
        if columns and not rows.empty:
            try:
                values = _on_cases(ws, columns, rows, materials)
                rows = rows.drop(columns=[c for c in columns if c in rows.columns])
                rows = pd.concat([rows, values.drop(columns=[ws.id_col])], axis=1)
            except Exception as error:  # noqa: BLE001 - shown on the page
                notes.append(f"the features could not be computed on the cases: "
                             f"{type(error).__name__}: {error}")
        cases = rows
    missing = [c for c in compare if c not in cases.columns]
    if missing and not cases.empty:
        notes.append(f"the cases carry no {', '.join(missing)} - no positives for it")
    event = None
    if not cases.empty and tc.event_column and tc.event_column in cases.columns:
        event = pd.to_datetime(cases[tc.event_column], errors="coerce")
    # Unset, each case lines up on its last row - the default, not a warning.
    cases = _days(cases, event, window)

    if ws.mode is NO_MODEL:
        # No model data: both groups are in the cases' own file, told apart by its target.
        cases, negatives = _from_cases_file(ws, cases, notes, seed)
    else:
        n_cases = int(cases["_case"].nunique()) if not cases.empty else 0
        negatives = _days(_negatives(ws, columns, compare, set(cases["_case"].astype(str)), notes,
                                     n_cases or tc.negatives, seed), None, window)
    series = [c for c in [*columns, *compare] if c in cases.columns or c in negatives.columns]
    # The pairs: each case beside a non-case - the cases in order, the non-cases by
    # how long their history is.
    timelines = {"positive": _timelines(cases, series, most_rows=False),
                 "negative": _timelines(negatives, series, most_rows=True)}
    pairs = list(zip(timelines["positive"], timelines["negative"]))

    last = {g: frame.sort_values("_days").groupby("_case").head(1) if not frame.empty else frame
            for g, frame in (("positive", cases), ("negative", negatives))}
    # What normalising reads against: the non-cases - or, with none, the cases themselves.
    against = negatives if not negatives.empty else cases
    ref = {s: _series(against[s]) for s in series if s in against.columns}
    empty = pd.Series(dtype=float)
    stats = {s: compare_groups(last["positive"][s] if s in last["positive"].columns else empty,
                               last["negative"][s] if s in last["negative"].columns else empty)
             for s in series}
    curves = {g: {s: _curve(frame, s, bin_days, ref.get(s) or {}) for s in series}
              for g, frame in (("positive", cases), ("negative", negatives))}

    return finite({
        "bin_days": bin_days, "window": window, "seed": seed,
        "features": [{"column": c, "key": f["key"], "name": f["name"], "run_id": f["run_id"]}
                     for c, f in columns.items()],
        "compare": [c for c in compare if c in series],
        "compare_choices": [c for c in compare_choices(ws, cases) if c not in columns],
        "pairs": [list(p) for p in pairs],
        "groups": {"positive": int(cases["_case"].nunique()) if not cases.empty else 0,
                   "negative": int(negatives["_case"].nunique()) if not negatives.empty else 0},
        "event": tc.event_column or "the last row of each case",
        "stats": stats, "negatives": ref, "curves": curves,
        "timelines": timelines,
        "notes": notes,
    })
