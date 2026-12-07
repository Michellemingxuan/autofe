"""Group statistics: how a feature differs between the positive and the negative
group (the Preliminary page) - each ``fn(pos, neg) -> float`` over the feature's
values, missing values dropped. A use case adds its own with @statistic in its
plugins file (validation.plugins). Beside them, the separating threshold and the
share of each group the feature reacts for past it (``cutoff``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from validation.plugins import statistic

__all__ = ["compare", "cutoff"]


@statistic("mean_diff", label="Mean difference", help="mean in the positive group - in the negative")
def mean_diff(pos: pd.Series, neg: pd.Series) -> float:
    return float(pos.mean() - neg.mean())


@statistic("median_diff", label="Median difference", help="median positive - median negative")
def median_diff(pos: pd.Series, neg: pd.Series) -> float:
    return float(pos.median() - neg.median())


@statistic("std_mean_diff", label="Standardised difference",
           help="mean difference over the pooled standard deviation (Cohen's d)")
def std_mean_diff(pos: pd.Series, neg: pd.Series) -> float:
    pooled = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
    return float((pos.mean() - neg.mean()) / pooled) if pooled and np.isfinite(pooled) else float("nan")


def _auc(pos: pd.Series, neg: pd.Series) -> float:
    """The chance a positive's value is above a negative's (ties count half)."""
    ranks = pd.concat([pos, neg]).rank()
    return float((ranks.iloc[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@statistic("separation", label="Separation (|2·AUC−1|)", format="number",
           help="how well the feature alone ranks positives above negatives, either way")
def separation(pos: pd.Series, neg: pd.Series) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    return float(abs(2 * _auc(pos, neg) - 1))


def cutoff(pos: pd.Series, neg: pd.Series) -> dict[str, float | str] | None:
    """The threshold that separates the groups best, on the side the separation
    found (positives above: value >= it; below: value <= it) - where the share of
    positives past it most exceeds the share of negatives. Each group's share past
    it is how many of its cases the feature reacts for."""
    if not len(pos) or not len(neg):
        return None
    sign = 1.0 if _auc(pos, neg) >= 0.5 else -1.0
    p, n = np.sort(sign * pos.to_numpy(float)), np.sort(sign * neg.to_numpy(float))
    candidates = np.unique(np.concatenate([p, n]))
    react_pos = 1 - np.searchsorted(p, candidates, "left") / len(p)       # share >= each
    react_neg = 1 - np.searchsorted(n, candidates, "left") / len(n)
    gap = react_pos - react_neg
    # Of thresholds as good as each other, the one that catches the most positives.
    best = int(np.flatnonzero(np.isclose(gap, gap.max()))[0])
    return {"cutoff": float(sign * candidates[best]), "cutoff_side": ">=" if sign > 0 else "<=",
            "react_pos": float(react_pos[best]), "react_neg": float(react_neg[best])}


def compare(pos: pd.Series, neg: pd.Series, names: list[str] | None = None) -> dict[str, float]:
    """Every statistic - or the named ones - of one feature, the groups' missing
    values dropped; the counts and missing rates with them."""
    from validation.plugins import STATISTICS

    out = {"n_pos": int(len(pos)), "n_neg": int(len(neg)),
           "missing_pos": float(pos.isna().mean()) if len(pos) else float("nan"),
           "missing_neg": float(neg.isna().mean()) if len(neg) else float("nan")}
    p, n = pd.to_numeric(pos, errors="coerce").dropna(), pd.to_numeric(neg, errors="coerce").dropna()
    for name, entry in STATISTICS.items():
        if names is None or name in names:
            try:
                out[name] = float(entry.fn(p, n))
            except Exception:  # noqa: BLE001 - one statistic failing leaves the others
                out[name] = float("nan")
    out.update(cutoff(p, n) or {})
    return out
