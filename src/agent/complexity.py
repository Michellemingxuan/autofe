"""How a feature is constructed, counted from its script - no data, no model.

The first of three readings of a feature's difficulty (docs/feature_complexity.md):
*construction complexity*, what the script does. The other two - the learnability
gap (could the base model have made it?) and discovery difficulty (how often is
it found?) - need data and runs; this one needs only the code, so every feature
gets it, built or not.

Counts, after the AutoFE and symbolic-regression literature:

* ``inputs`` - the distinct data columns the build script reads: base columns,
  source columns, aggregate columns. The feature's *order* (OpenFE). The id,
  ``as_of`` and a source's time column are not inputs: they place a row, the
  window counts the time.
* ``operators`` - the computation nodes of the build script, by kind
  (``by_kind``): arithmetic, logic (comparisons, masks, missingness),
  conditional (where, when, clip ...), aggregation (sum, nunique, tail ...),
  transform (log, rank, diff, rolling ...). Plumbing - merge, join, groupby,
  set_index, rename, fillna - is not counted. PySR's node count, restricted to
  the nodes that compute.
* ``aggregate_operators`` - the same count over the code of the aggregates the
  build reads, kept apart: an aggregate makes several columns and the feature may
  use one.
* ``depth`` - aggregations stacked on the way from raw events to the feature
  (Deep Feature Synthesis): 0 for a row-wise feature, 1 for a summary of events
  (in the build, or a by-transaction aggregate), 2 for a summary of a by-period
  aggregate, and so on.
* ``tables`` - the sources and aggregates the build reads.
* ``time_windows`` - distinct time cuts: ``Timedelta(days=N)``, ``date_sub(.., N)``,
  ``rolling(N)``, an aggregate's ``window_days``, and a number compared with a
  value computed from ``as_of``.
* ``lines`` - lines of build code, comments and blanks out.

The counts group into three levels (``level``): simple, moderate, complex - the
first whose limits a feature keeps. A run may cap the level (Discover's
complexity constraint, RunParams.max_complexity): a feature above it is refused
before it runs, with the counts that are over.
"""

from __future__ import annotations

import ast
from typing import Any, Iterable

__all__ = ["construction", "KINDS", "LEVELS", "choices", "level", "over", "describe_levels"]

# Each level's limits, inclusive; a feature over the moderate ones is complex.
LIMITS = {"simple": {"depth": 1, "operators": 4, "inputs": 2, "time_windows": 1},
          "moderate": {"depth": 1, "operators": 10, "inputs": 4, "time_windows": 2}}
LEVELS = ("simple", "moderate", "complex")
_WORDS = {"depth": "stacked aggregation", "operators": "operations", "inputs": "input columns",
          "time_windows": "time windows"}


def over(counts: dict[str, Any], cap: str) -> list[str]:
    """The counts above a level's limits, in words ("depth 2 > 1") - none for complex."""
    return [f"{k} {counts.get(k, 0)} > {most}" for k, most in LIMITS.get(cap, {}).items()
            if counts.get(k, 0) > most]


def level(counts: dict[str, Any]) -> str:
    """The first level whose limits the counts keep."""
    return next((lv for lv in LIMITS if not over(counts, lv)), "complex")


def choices() -> list[dict[str, str]]:
    """The levels as Discover offers them, each with its limits in words."""
    return [{"level": lv, "limits": ", ".join(f"≤ {most} {_WORDS[k]}" for k, most in LIMITS[lv].items())
             if lv in LIMITS else "no limit"} for lv in LEVELS]


def describe_levels(cap: str) -> str:
    """The limits of a level up to ``cap``, for the agent's prompt."""
    return "; ".join(f"{lv}: " + ", ".join(f"at most {most} {_WORDS[k]}" for k, most in LIMITS[lv].items())
                     for lv in LEVELS[:LEVELS.index(cap) + 1] if lv in LIMITS)

KINDS = ("arithmetic", "logic", "conditional", "aggregation", "transform")

_CALLS = {
    "arithmetic": {"add", "sub", "subtract", "mul", "multiply", "div", "divide", "truediv",
                   "floordiv", "mod", "pow", "power", "abs", "round", "floor", "ceil", "sign",
                   "negative", "reciprocal"},
    "logic": {"isna", "isnull", "notna", "notnull", "isnan", "isnull", "eq", "ne", "lt", "le",
              "gt", "ge", "logical_and", "logical_or", "logical_not", "any", "all"},
    "conditional": {"where", "mask", "select", "when", "otherwise", "clip", "between", "isin",
                    "cut", "qcut", "digitize", "minimum", "maximum", "greatest", "least",
                    "coalesce", "case_when"},
    "aggregation": {"sum", "mean", "median", "count", "size", "nunique", "max", "min", "std",
                    "var", "first", "last", "quantile", "mode", "prod", "skew", "kurt", "sem",
                    "head", "tail", "nth", "idxmax", "idxmin", "countDistinct",
                    "count_distinct", "approx_count_distinct", "avg", "stddev", "variance",
                    "collect_list", "collect_set", "value_counts", "percentile_approx"},
    "transform": {"log", "log1p", "log2", "log10", "exp", "expm1", "sqrt", "square", "rank",
                  "diff", "shift", "pct_change", "rolling", "ewm", "expanding", "cumsum",
                  "cumprod", "cummax", "cummin", "cumcount", "lag", "lead", "datediff",
                  "months_between", "row_number", "dense_rank", "percent_rank", "zscore",
                  "tanh", "sin", "cos", "arctan"},
}
_KIND_OF = {name: kind for kind, names in _CALLS.items() for name in names}
_GROUP = {"groupby", "groupBy"}
_BINOP = {ast.BitAnd: "logic", ast.BitOr: "logic", ast.BitXor: "logic"}
_DAY_CALLS = {"Timedelta", "timedelta", "DateOffset", "date_sub", "date_add", "rolling"}
# Aggregate kinds whose output is one row per model id: already a summary of events.
_PER_ID = {"transaction"}


def _strings(node: ast.AST) -> Iterable[str]:
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            yield n.value


def _number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _number(node.operand)
        return -inner if inner is not None else None
    return None


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _operators(tree: ast.AST) -> dict[str, int]:
    counts = dict.fromkeys(KINDS, 0)
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp):
            counts[_BINOP.get(type(n.op), "arithmetic")] += 1
        elif isinstance(n, ast.UnaryOp):
            counts["logic" if isinstance(n.op, (ast.Invert, ast.Not)) else "arithmetic"] += 1
        elif isinstance(n, ast.Compare):
            counts["logic"] += len(n.ops)
        elif isinstance(n, ast.BoolOp):
            counts["logic"] += len(n.values) - 1
        elif isinstance(n, ast.Call):
            kind = _KIND_OF.get(_call_name(n))
            if kind:
                counts[kind] += 1
            # Named aggregation: .agg(total=("amount", "sum")) - the function is a string.
            if _call_name(n) in {"agg", "aggregate"}:
                for v in [*n.args, *(k.value for k in n.keywords)]:
                    for s in _strings(v):
                        if _KIND_OF.get(s) == "aggregation":
                            counts["aggregation"] += 1
    return counts


def _time_names(tree: ast.AST) -> set[str]:
    """Names assigned from an expression that reads ``as_of``: an age, a gap in days."""
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and "as_of" in set(_strings(n.value)):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    return names


def _windows(tree: ast.AST) -> set[float]:
    found: set[float] = set()
    timed = _time_names(tree)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _call_name(n) in _DAY_CALLS:
            for v in [*n.args, *(k.value for k in n.keywords if k.arg in (None, "days", "window"))]:
                if (x := _number(v)) is not None:
                    found.add(x)
        elif isinstance(n, ast.Compare) and timed:
            sides = [n.left, *n.comparators]
            if any(isinstance(s, ast.Name) and s.id in timed for s in sides):
                found |= {x for s in sides if (x := _number(s)) is not None}
    return found


def _groups(tree: ast.AST) -> bool:
    return any(isinstance(n, ast.Call) and _call_name(n) in _GROUP for n in ast.walk(tree))


def _lines(code: str) -> int:
    return sum(1 for line in code.splitlines() if line.strip() and not line.strip().startswith("#"))


def construction(code: str, columns: Iterable[str] = (), sources: Iterable[str] = (),
                 aggregates: dict[str, dict[str, Any]] | None = None,
                 placing: Iterable[str] = ()) -> dict[str, Any] | None:
    """The construction counts of one feature script (the module docstring).

    `columns` are the data columns the script could read - base, source and
    aggregate columns; `sources` the sources it reads; `aggregates` the specs of
    the aggregates it reads (their ``code``, ``period``, ``window_days``);
    `placing` the columns that place a row
    rather than carry a value (the id, ``as_of``, time columns). None when the code
    does not parse.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    aggregates = aggregates or {}
    skip = {"as_of", "period_end", *placing}
    known = set(columns) - skip
    inputs = sorted(set(_strings(tree)) & known)
    by_kind = _operators(tree)

    groups = _groups(tree)
    agg_ops, windows = 0, _windows(tree)
    depth = 1 if groups else 0
    for spec in aggregates.values():
        try:
            agg_tree = ast.parse(spec.get("code") or "")
        except SyntaxError:
            agg_tree = None
        if agg_tree is not None:
            agg_ops += sum(_operators(agg_tree).values())
            windows |= _windows(agg_tree)
        if spec.get("window_days"):
            windows.add(float(spec["window_days"]))
        # The aggregate is one summary. A by-period one has several rows per id, so
        # a build that groups it summarises the summary; a by-transaction one is one
        # row per id already, and grouping it again stacks nothing.
        stacked = groups and spec.get("period") not in _PER_ID
        depth = max(depth, 2 if stacked else 1)
    counts = {"inputs": len(inputs), "input_columns": inputs,
              "operators": sum(by_kind.values()), "by_kind": by_kind,
              "aggregate_operators": agg_ops, "depth": depth,
              "tables": len(set(sources)) + len(aggregates),
              "time_windows": len(windows), "lines": _lines(code)}
    return {**counts, "level": level(counts)}
