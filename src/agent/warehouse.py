"""Evaluation on the full data: each feature as BigQuery SQL, exported, downloaded.

The screen runs a feature's ``build()`` locally on a sample; the full data - the
model splits and the additional sources, far larger - lives in BigQuery. So an
evaluation with ``agent.warehouse.enabled``:

1. **translates** each chosen feature - its ``build()`` code, the linkage of its
   sources, its aggregates - into one BigQuery query (a model call, ``TRANSLATOR``);
2. **checks** the query on the screen ids against the values the screen computed
   (``<run>/values/<name>.parquet``): with `base` every screened id - the population
   a rank or a mean was taken over - it must give the same value per id on up to
   ``check_rows`` of them, within ``tolerance`` - all but ``max_differ`` of them, as
   the warehouse and the screen's local sample can disagree on a few source rows; a mismatch goes back to the model with the rows that differ, up to
   ``max_attempts`` drafts;
3. **exports** the checked query over every id of the split tables - a table, then
   ``EXPORT DATA`` to ``bucket`` in CSV shards, combined into one file;
4. **downloads** that file and joins the column onto the local splits by id - the
   rest of the evaluation (the model, the verdicts) runs as before.

The query's contract::

    base                 a table of ids: <id_column> - every id of the splits, or on
                         the check the screen ids
    <the split tables>   train / valid / test, by their names in agent.warehouse.splits
    <the source tables>  by their names in agent.warehouse.sources
    -> one row per id of base: <id_column>, <feature name>

The checked SQL is kept (``<eval>/sql/<column>.sql``, and by feature and code in
``<run_dir>/warehouse/``), so a feature is translated once.

The BigQuery side uses the analyst's own tools - ``bq_to_gcs`` (run_query,
estimate_query, combine_csv_shards, load_df_to_bq) and ``gcs_data_manager.api``
(download_file) - imported only here, only when used: they are in the private
environment.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

__all__ = ["BigQuery", "Draft", "TRANSLATOR", "WAREHOUSES", "Warehouse", "check", "compose",
           "materialise", "translate"]


class Warehouse:
    """Where the full data is: run a query, export one to files, download a file."""

    def __init__(self, cfg: Any):
        self.cfg = cfg                       # agent.warehouse

    def estimate(self, sql: str) -> int:
        """Bytes the query would scan (a dry run)."""
        raise NotImplementedError

    def query(self, sql: str) -> pd.DataFrame:
        """A small result, as a frame (the checks)."""
        raise NotImplementedError

    def upload_ids(self, ids: pd.Series, name: str) -> str:
        """A table of ids, for the checks; its full name."""
        raise NotImplementedError

    def export(self, sql: str, name: str) -> str:
        """The query's result as one CSV in the bucket, header first; its gs:// uri."""
        raise NotImplementedError

    def download(self, uri: str, path: Path) -> Path:
        raise NotImplementedError


class BigQuery(Warehouse):
    """BigQuery and GCS through the analyst's tools (bq_to_gcs, gcs_data_manager)."""

    def _tools(self) -> Any:
        if self.cfg.tools_path and self.cfg.tools_path not in sys.path:
            sys.path.insert(0, self.cfg.tools_path)
        try:
            import bq_to_gcs
        except ImportError as exc:
            raise ImportError("bq_to_gcs is not importable - it and gcs_data_manager are the "
                              "private environment's; set agent.warehouse.tools_path to their "
                              "folder") from exc
        if self.cfg.billing_project:
            bq_to_gcs.BILLING_PROJECT = self.cfg.billing_project
        return bq_to_gcs

    def estimate(self, sql: str) -> int:
        return int(self._tools().estimate_query(sql))

    def query(self, sql: str) -> pd.DataFrame:
        return self._tools().get_bq_client().query(sql).result().to_dataframe()

    def upload_ids(self, ids: pd.Series, name: str) -> str:
        table = f"{self.cfg.dataset}.{name}"
        self._tools().load_df_to_bq(pd.DataFrame({ids.name: ids.astype(str)}), table)
        return table

    def export(self, sql: str, name: str) -> str:
        tools = self._tools()
        table = f"{self.cfg.dataset}.{name}"
        uri = f"{self.cfg.bucket.rstrip('/')}/{name}/{name}-*.csv"
        tools.run_query(f"CREATE OR REPLACE TABLE `{table}` AS\n{sql};\n"
                        f"EXPORT DATA OPTIONS (uri = '{uri}', format = 'CSV', overwrite = true, "
                        f"header = false, field_delimiter = ',') AS SELECT * FROM `{table}`;")
        return tools.combine_csv_shards(uri, table_id=table, delete_shards=True)

    def download(self, uri: str, path: Path) -> Path:
        self._tools()
        from gcs_data_manager import api as gcs

        return Path(gcs.download_file(uri, path))


WAREHOUSES: dict[str, type[Warehouse]] = {"bigquery": BigQuery}


# ------------------------------------------------------------ the SQL
class Draft(BaseModel):
    sql: str = Field(description="One BigQuery query over `base` and the tables named: one row "
                                 "per id of base - the id column and the feature column")
    notes: str = Field(default="", description="How it maps the Python: what each part does")


TRANSLATE = """You write BigQuery SQL that computes a credit-model feature exactly as a Python
function computed it on a sample, so it can be built over the full data.

The query may read:
* `base` - one column `{id}`: the ids to compute the feature for (every id of the model's
  splits; on the check, the sample's ids the Python ran on). Its ids look like the split
  tables' `{id}`. A statistic over all ids (a rank, a quantile, a mean) is over `base`'s
  ids, as the Python's was over its `base`.
* the model's split tables: {splits}
* the additional sources' tables: {sources}
It returns one row per id of `base`, with exactly two columns: `{id}` and `{name}`. An id
with nothing to compute from gets the value the Python gives it (often NULL or 0 -
read the code). Write `WITH ... SELECT ...` or `SELECT ...`; `base` is defined for you.
BigQuery dialect: backticked table names, SAFE_DIVIDE, DATE_DIFF, QUALIFY, etc.

{how_ids}

The feature: `{name}` ({level}) - {description}

The Python that computed it on the sample (build(spark, sources, base): `base` holds
the ids and the model's columns; `sources[<name>]` the source's rows linked to each id,
with `as_of`):
```python
{code}
```
{linkage}{aggregates}"""

RETRY = """
Your draft {n}:
```sql
{sql}
```
It was run on {rows} screen ids and compared with the values the Python computed: {said}
{examples}
Write the query again, so it gives the Python's values."""


def compose(base_sql: str, sql: str) -> str:
    """The agent's query with `base` defined in front: its own WITH continues ours."""
    body = sql.strip().rstrip(";")
    head = f"WITH base AS (\n{base_sql}\n)"
    if re.match(r"(?is)^with\s", body):
        rest = re.sub(r"(?is)^with\s+", "", body, count=1)
        return f"{head},\n{rest}"
    return f"{head}\n{body}"


def _base_sql(table_or_tables: list[str], id_col: str) -> str:
    return "\nUNION DISTINCT\n".join(f"SELECT CAST({id_col} AS STRING) AS {id_col} FROM `{t}`"
                                    for t in table_or_tables)


def check(result: pd.DataFrame, screened: pd.DataFrame, id_col: str, name: str,
          tolerance: float, max_differ: float = 0.0) -> dict[str, Any]:
    """The query's values against the screened ones, id by id: passed - at most
    ``max_differ`` of the ids differ - and what differs."""
    if id_col not in result.columns or name not in result.columns:
        return {"ok": False, "said": f"the result has columns {list(result.columns)}, not "
                                     f"`{id_col}` and `{name}`", "examples": []}
    got = result.assign(**{id_col: result[id_col].astype(str)})
    if got[id_col].duplicated().any():
        dup = got[id_col][got[id_col].duplicated()].iloc[0]
        return {"ok": False, "said": f"ids repeat (e.g. {dup}) - one row per id", "examples": []}
    want = screened.assign(id=screened["id"].astype(str)).set_index("id")["value"]
    got = got.set_index(id_col)[name]
    missing = want.index.difference(got.index)
    got = pd.to_numeric(got.reindex(want.index), errors="coerce").astype(float)
    want = want.astype(float)
    scale = max(1.0, float(np.nanmax(np.abs(want.to_numpy()))) if want.notna().any() else 1.0)
    same = (got.isna() & want.isna()) | ((got - want).abs() <= tolerance * scale)
    bad = want.index[~same]
    out = {"ok": len(bad) <= max_differ * len(want), "rows": int(len(want)), "differ": int(len(bad)),
           "missing_ids": int(len(missing)),
           "examples": [{"id": i, "python": None if pd.isna(want[i]) else float(want[i]),
                         "sql": None if pd.isna(got[i]) else float(got[i])} for i in bad[:8]]}
    out["said"] = (("every value matches" if not len(bad) else
                    f"{len(bad)} of {len(want)} differ, within the {max_differ:.2%} allowed")
                   if out["ok"] else
                   f"{len(bad)} of {len(want)} differ" + (f" ({len(missing)} ids missing)" if len(missing) else ""))
    return out


def _ask(cfg: Any, prompt: str) -> Draft:
    """One model call for a draft, traced like the other one-off calls."""
    from agents import Agent

    from agent.agent import FirstAnswer
    from agent.llm import build_model, model_settings, run_sync
    from agent.llm_trace import TraceHooks, store_for

    agent = Agent(name="sql_translator", instructions="You translate Python features into "
                  "BigQuery SQL, exactly.", model=build_model(
                      cfg.agent.llm, log_dir=Path(cfg.agent.run_dir) / "llm_logs"),
                  model_settings=model_settings(cfg.agent.llm),
                  output_type=FirstAnswer(Draft))
    hooks = TraceHooks(store_for(cfg), f"sql_{time.strftime('%Y%m%d_%H%M%S')}", "sql_translator",
                       kind="sql_translator")
    return run_sync(agent, prompt, max_turns=2, hooks=hooks).final_output


# The model call; tests put a stand-in here.
TRANSLATOR: Callable[[Any, str], Draft] = _ask


def _prompt(cfg: Any, feature: dict[str, Any], id_col: str, how_ids: str) -> str:
    wh = cfg.agent.warehouse
    linkage = "".join(f"\nThe linkage of `{src}` (link(base_ids, source) - how its rows meet "
                      f"each id):\n```python\n{code}\n```\n"
                      for src, code in (feature.get("linkage") or {}).items())
    aggregates = "".join(f"\nThe aggregate `{n}` (sources[\"{n}\"]: {json.dumps({k: v for k, v in a.items() if k != 'code'})}):\n"
                         f"```python\n{a.get('code', '')}\n```\n"
                         for n, a in (feature.get("aggregates") or {}).items())
    return TRANSLATE.format(
        id=id_col, name=feature["name"], level=feature.get("level", ""),
        description=feature.get("description", ""), code=feature["code"],
        splits=", ".join(f"{k}: `{v}`" for k, v in wh.splits.items()) or "none named",
        sources=", ".join(f"{k}: `{v}`" for k, v in wh.sources.items()) or "none named",
        how_ids=how_ids, linkage=linkage, aggregates=aggregates)


def translate(cfg: Any, wh: Warehouse, feature: dict[str, Any], screened: pd.DataFrame,
              emit: Callable[..., None], tag: str) -> dict[str, Any]:
    """A feature as checked SQL: drafts until one gives the screened values on the
    check ids, or ``max_attempts`` are used. Returns {ok, sql, attempts, check}."""
    w = cfg.agent.warehouse
    id_col = w.id_column or cfg.data.id_cols[0]
    population = screened.dropna(subset=["id"])
    sample = population.sample(n=min(w.check_rows, len(population)), random_state=0)
    # base is every screened id, not just the compared ones: a feature that ranks or
    # scales against the other ids (rank, quantile, mean) gives the screened values
    # only over the population the Python built it on.
    ids = wh.upload_ids(population["id"].rename(id_col), f"autofe_check_{tag}")
    prompt = _prompt(cfg, feature, id_col, cfg.data.id_format and f"How an id encodes its parts: "
                                                                   f"{cfg.data.id_format}" or "")
    attempts: list[dict[str, Any]] = []
    for n in range(1, w.max_attempts + 1):
        draft = TRANSLATOR(cfg, prompt)
        sql = compose(f"SELECT CAST({id_col} AS STRING) AS {id_col} FROM `{ids}`", draft.sql)
        try:
            if w.max_gb is not None and (gb := wh.estimate(sql) / 1e9) > w.max_gb:
                result = {"ok": False, "said": f"it would scan {gb:,.1f} GB, over the "
                                                f"{w.max_gb:,.1f} GB allowed - scan less", "examples": []}
            else:
                result = check(wh.query(sql), sample, id_col, feature["name"], w.tolerance,
                               w.max_differ)
        except Exception as exc:  # noqa: BLE001 - the error goes back to the model
            result = {"ok": False, "said": f"it failed: {type(exc).__name__}: {str(exc)[:600]}",
                      "examples": []}
        attempts.append({"sql": draft.sql, "notes": draft.notes, **result})
        emit("sql_checked", feature=feature["column"], attempt=n, ok=result["ok"],
             said=result["said"], rows=result.get("rows"), differ=result.get("differ"))
        if result["ok"]:
            return {"ok": True, "sql": draft.sql, "attempts": attempts}
        prompt += RETRY.format(n=n, sql=draft.sql, rows=result.get("rows", len(sample)),
                               said=result["said"],
                               examples=("Rows that differ (python vs sql): " + json.dumps(
                                   result["examples"])) if result["examples"] else "")
    return {"ok": False, "sql": attempts[-1]["sql"] if attempts else "", "attempts": attempts}


# ------------------------------------------------------------ the evaluation's frames
def _cache_key(feature: dict[str, Any], w: Any) -> str:
    what = {k: feature.get(k) for k in ("name", "code", "linkage", "aggregates")}
    what["tables"] = {"splits": w.splits, "sources": w.sources, "id": w.id_column}
    return hashlib.sha256(json.dumps(what, sort_keys=True, default=str).encode()).hexdigest()[:16]


def materialise(evaluation: Any) -> dict[str, pd.DataFrame]:
    """The evaluation's splits, read locally, with each chosen feature's column built
    in the warehouse: translated, checked, exported, downloaded, joined by id."""
    from validation.data import read_frame

    ws, cfg = evaluation.ws, evaluation.ws.cfg
    w = cfg.agent.warehouse
    if not w.splits:
        raise ValueError("agent.warehouse.splits names no tables - the full data's splits")
    wh = WAREHOUSESw.backend
    id_col = w.id_column or cfg.data.id_cols[0]
    frames = {split: read_frame(cfg.data, path) for split, path in cfg.data.paths.items()}
    keep = Path(cfg.agent.run_dir) / "warehouse"
    keep.mkdir(parents=True, exist_ok=True)
    out_dir = evaluation.folder / "sql"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = evaluation.eval_id.replace("-", "_")
    for f in evaluation.chosen:
        column = f["column"]
        cached = keep / f"{_cache_key(f, w)}.json"
        if cached.exists():
            done = json.loads(cached.read_text())
            evaluation.emit("eval_log", message=f"{column}: its checked SQL from before")
        else:
            values = Path(cfg.agent.run_dir) / f["run_id"] / "values" / f"{f['name']}.parquet"
            if not values.exists():
                raise FileNotFoundError(f"{f['key']}: no screened values to check its SQL against "
                                        f"({values})")
            screened = pd.read_parquet(values)
            screened.columns = ["id", "value"]
            evaluation.emit("eval_log", message=f"{column}: writing it as BigQuery SQL, checked "
                                                f"on {min(w.check_rows, len(screened))} screen ids")
            done = translate(cfg, wh, {**f, "column": column}, screened, evaluation.emit,
                             f"{tag}_{_safe(column)}")
            (out_dir / f"{column}.attempts.json").write_text(json.dumps(done["attempts"], indent=2))
            if not done["ok"]:
                raise RuntimeError(f"{column}: no SQL gave the screened values in "
                                   f"{w.max_attempts} drafts - last: {done['attempts'][-1]['said']}")
            cached.write_text(json.dumps({"ok": True, "sql": done["sql"], "key": f["key"]}))
        (out_dir / f"{column}.sql").write_text(done["sql"])
        full = compose(_base_sql(list(w.splits.values()), id_col), done["sql"])
        if w.max_gb is not None and (gb := wh.estimate(full) / 1e9) > w.max_gb:
            raise RuntimeError(f"{column}: the full query would scan {gb:,.1f} GB, over "
                               f"agent.warehouse.max_gb ({w.max_gb:,.1f})")
        evaluation.emit("eval_log", message=f"{column}: building it over the full data in BigQuery")
        uri = wh.export(full, f"autofe_{tag}_{_safe(column)}")
        local = wh.download(uri, evaluation.folder / "code" / f"{_safe(column)}.csv")
        built = pd.read_csv(local, dtype={id_col: str})
        values = built.set_index(id_col)[f["name"]]
        evaluation.emit("eval_log", message=f"{column}: {len(values):,} ids built, from {uri}")
        for frame in frames.values():
            frame[column] = frame[ws.id_col].astype(str).map(values)
    return frames


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)[:60]
