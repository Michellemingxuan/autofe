"""pot_us_sbs's own metrics: aida_ml_metrics' regression Gini, accuracy and its
deviation, as the model's reviewers read them. Listed in configs/pot_us_sbs.yaml (``plugins``); each
shows as a "Δ" column on Metrics results, measured on every split with its gain over
base. aida_ml_metrics is imported only when a metric is computed - it is installed
in the private environment alone.
"""

from validation.plugins import metric

_ARGS = dict(n_bins=10, weight=None, rounding=5, binning_type="uniform_population")


@metric("aida_gini", label="Gini (aida)",
        help="aida_ml_metrics regression Gini: 10 uniform-population bins")
def aida_gini(df, true_col, pred_col):
    from aida_ml_metrics.regression import gini

    return float(gini(data=df, label=true_col, score=pred_col, **_ARGS)["gini"])


@metric("aida_accuracy", label="Accuracy (aida)",
        help="aida_ml_metrics regression accuracy: 10 uniform-population bins")
def aida_accuracy(df, true_col, pred_col):
    from aida_ml_metrics.regression import accuracy

    return float(accuracy(data=df, label=true_col, score=pred_col, **_ARGS)["accuracy"])


@metric("aida_accuracy_deviation", label="Accuracy deviation (aida)", higher_is_better=False,
        help="aida_ml_metrics regression accuracy's deviation: lower is better")
def aida_accuracy_deviation(df, true_col, pred_col):
    from aida_ml_metrics.regression import accuracy

    out = accuracy(data=df, label=true_col, score=pred_col, **_ARGS)
    if "aida_accuracy_deviation" not in out:     # say what the result holds instead
        raise KeyError(f"aida_accuracy_deviation is not in accuracy's result: {sorted(out)}")
    return float(out["aida_accuracy_deviation"])
