"""Scoring metrics.

``cal_acc_worker``, ``calc_accuracy``, ``calc_adj_gini`` and ``capture_rate`` keep
the exact math supplied for the project; the only additions are guards that make
degenerate inputs (empty frame, zero actual total) return NaN instead of raising.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from validation.plugins import metric

MISSING_SENTINEL = -9999


# --------------------------------------------------------------------------- #
# Accuracy and Gini
# --------------------------------------------------------------------------- #
def cal_acc_worker(dsn: pd.DataFrame, y_pred: str, y_act: str) -> float:
    return ((dsn[y_pred] - dsn[y_act]).abs().sum() / dsn[y_act].abs().sum())


@metric("accuracy", label="Accuracy", help="1 - the mean relative error across score deciles")
def _accuracy(df: pd.DataFrame, true_var: str, pred_var: str) -> float:
    return calc_accuracy(df, true_var, pred_var)


def calc_accuracy(df: pd.DataFrame, true_var: str, pred_var: str, k: int = 10) -> float:
    """
    This funciton returns the accuracy of model predicitons, accuracy is defined as
         1 - sum of abs(true - prediction) across bins / k
    df: dataframe with the true values and predicted values
    true_var: col name of the true values
    pred_var: col name of the predicted values
    k: number of bins used for accuracy calculation, 10 by default
    """
    df = df.loc[~((df[true_var].isnull()) | (df[true_var] == MISSING_SENTINEL))]
    n = len(df)
    if n == 0:
        return float("nan")
    y = df.sort_values(pred_var, ascending=False)
    y['rank'] = list(range(n))
    y['grp'] = y['rank'].apply(lambda x: math.floor(k * x / n))
    z = y.groupby(by=['grp'])[[pred_var, true_var]].mean()
    if z[true_var].abs().sum() == 0:
        return float("nan")
    return (1 - cal_acc_worker(z, pred_var, true_var))


@metric("accuracy_deviation", label="Accuracy deviation", higher_is_better=False,
        help="How unevenly the model's error is spread across score deciles: the standard "
             "deviation of each decile's |mean predicted - mean actual|, over the mean actual "
             "- lower is better")
def _accuracy_deviation(df: pd.DataFrame, true_var: str, pred_var: str) -> float:
    return calc_accuracy_deviation(df, true_var, pred_var)


def calc_accuracy_deviation(df: pd.DataFrame, true_var: str, pred_var: str, k: int = 10) -> float:
    """The spread of the error behind calc_accuracy: the same k bins by score, each
    bin's |mean predicted - mean actual| over the mean |actual| of the bins - so
    accuracy is 1 minus their mean, and this is their standard deviation.

    Each bin's error is scaled by the overall mean, not by its own: scaled by its
    own, a low-risk bin's tiny actual rate turns a small miss into a huge share, and
    a model that ranks better - emptier low bins - would read as less even."""
    df = df.loc[~((df[true_var].isnull()) | (df[true_var] == MISSING_SENTINEL))]
    n = len(df)
    if n == 0:
        return float("nan")
    y = df.sort_values(pred_var, ascending=False)
    grp = np.floor(k * np.arange(n) / n).astype(int)
    z = y[[pred_var, true_var]].groupby(grp).mean()
    scale = z[true_var].abs().mean()
    if len(z) < 2 or scale == 0:
        return float("nan")
    return float(((z[pred_var] - z[true_var]).abs() / scale).std(ddof=0))


# Errors of an amount: for a regression (a balance, a ugboost model's target).
def _scored(df: pd.DataFrame, true_var: str, pred_var: str) -> pd.DataFrame:
    df = df[[true_var, pred_var]].dropna()
    return df[df[true_var] != MISSING_SENTINEL]


@metric("rmse", label="RMSE", help="Root mean squared error - lower is better",
        higher_is_better=False, tasks=("regression",))
def _rmse(df: pd.DataFrame, true_var: str, pred_var: str) -> float:
    d = _scored(df, true_var, pred_var)
    return float(np.sqrt(((d[true_var] - d[pred_var]) ** 2).mean())) if len(d) else float("nan")


@metric("mae", label="MAE", help="Mean absolute error - lower is better",
        higher_is_better=False, tasks=("regression",))
def _mae(df: pd.DataFrame, true_var: str, pred_var: str) -> float:
    d = _scored(df, true_var, pred_var)
    return float((d[true_var] - d[pred_var]).abs().mean()) if len(d) else float("nan")


@metric("r2", label="R²", help="Share of the target's variance the model explains",
        tasks=("regression",))
def _r2(df: pd.DataFrame, true_var: str, pred_var: str) -> float:
    d = _scored(df, true_var, pred_var)
    total = ((d[true_var] - d[true_var].mean()) ** 2).sum()
    return float(1 - ((d[true_var] - d[pred_var]) ** 2).sum() / total) if total else float("nan")


# Adjusted GINI --> we take every sample, rather than taking decile.
@metric("adj_gini", label="Gini", help="Adjusted Gini: the model's Gini over the best possible")
def calc_adj_gini(df: pd.DataFrame, true_var: str, pred_var: str) -> float:
    """
    This funciton returns the Enhanced Gini of model predicitons
    df: dataframe with the true values and predicted values
    true_var: col name of the true values
    pred_var: col name of the predicted values
    """
    df = df.dropna(subset=[true_var])
    if df.empty:
        return float("nan")
    total = df[true_var].sum()
    if total == 0:
        return float("nan")
    y1 = df[[true_var, pred_var]].sort_values(pred_var, ascending=False)[true_var].cumsum().values / total
    y2 = df[[true_var, pred_var]].sort_values(true_var, ascending=False)[true_var].cumsum().values / total
    x1 = ((2 * y1.sum() - y1[-1]) / df.shape[0]) - 1  # 2 x AUC minus 1
    x2 = ((2 * y2.sum() - y2[-1]) / df.shape[0]) - 1
    if x2 == 0:
        return float("nan")
    return x1 / x2


def capture_rate(df: pd.DataFrame, actual: str, pred: str, percent: float = 0.05) -> float:
    df = df[~df[actual].isnull()]
    if df.empty or df[actual].sum() == 0:
        return float("nan")
    df = df.sort_values(by=[pred], ascending=[False])
    num_rows = int(len(df) * (percent))
    return df.head(num_rows)[actual].sum() / df[actual].sum()


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def evaluate_predictions(
    df: pd.DataFrame,
    true_var: str,
    pred_var: str,
    capture_percents: Sequence[float] = (0.01, 0.05, 0.10),
    accuracy_bins: int = 10,
) -> Dict[str, float]:
    """Full metric bundle for one split of one model."""
    scored = df[[true_var, pred_var]].copy()
    out: Dict[str, float] = {
        "n_rows": float(len(scored)),
        "adj_gini": calc_adj_gini(scored, true_var, pred_var),
        "accuracy": calc_accuracy(scored, true_var, pred_var, k=accuracy_bins),
        "actual_mean": float(scored[true_var].mean()) if len(scored) else float("nan"),
        "pred_mean": float(scored[pred_var].mean()) if len(scored) else float("nan"),
    }
    for percent in capture_percents:
        out[f"capture_rate_{percent:g}"] = capture_rate(scored, true_var, pred_var, percent)
    return out


def gini_gain(challenger: float, champion: float) -> Dict[str, float]:
    """Absolute and relative lift of a challenger Gini over the champion's."""
    if champion is None or np.isnan(champion) or np.isnan(challenger):
        return {"gini_gain": float("nan"), "gini_gain_pct": float("nan")}
    gain = challenger - champion
    pct = gain / abs(champion) if champion != 0 else float("nan")
    return {"gini_gain": float(gain), "gini_gain_pct": float(pct)}


# aida_ml_metrics' regression measures - ugboost's defaults (UGBoost.metrics).
# The library is in the private environment only: imported when one is computed.
_AIDA = dict(n_bins=10, weight=None, rounding=5, binning_type="uniform_population")


def _aida(fn: str, df: pd.DataFrame, true_col: str, pred_col: str) -> dict:
    import aida_ml_metrics.regression as aida

    return getattr(aida, fn)(data=df, label=true_col, score=pred_col, **_AIDA)


def _key(out: dict, entry: str, column: Optional[str] = None) -> float:
    """``out[entry]``: a number, or (accuracy) a one-row frame read at ``column``."""
    if entry not in out:                     # say what the result holds instead
        raise KeyError(f"{entry} is not in aida_ml_metrics' result: {sorted(out)}")
    value = out[entry]
    if isinstance(value, pd.DataFrame):
        column = column or entry
        if column not in value.columns:
            raise KeyError(f"{column} is not in aida_ml_metrics' {entry}: {list(value.columns)}")
        return float(value[column].iloc[0])
    return float(value)


@metric("aida_gini", label="Gini (aida)", families=["ugboost"],
        help="aida_ml_metrics regression Gini: 10 uniform-population bins")
def _aida_gini(df, true_col, pred_col):
    # aida gives Gini and accuracy in percent (92.1) but the deviation as a fraction
    # (0.08); every rate here is a fraction, as adj_gini is.
    return _key(_aida("gini", df, true_col, pred_col), "gini") / 100


@metric("aida_accuracy", label="Accuracy (aida)", families=["ugboost"],
        help="aida_ml_metrics regression accuracy: 10 uniform-population bins")
def _aida_accuracy(df, true_col, pred_col):
    return _key(_aida("accuracy", df, true_col, pred_col), "accuracy") / 100


@metric("aida_accuracy_deviation", label="Accuracy deviation (aida)", families=["ugboost"],
        higher_is_better=False, help="aida_ml_metrics regression accuracy's deviation - lower is better")
def _aida_accuracy_deviation(df, true_col, pred_col):
    return _key(_aida("accuracy", df, true_col, pred_col), "accuracy", "accuracy_deviation")
