# The verdict: when a feature passes an evaluation

An evaluation (Evaluate, or the `autofe` pipeline) ends with a verdict on each new
feature: **PASS** or **FAIL**, with the gate it failed at and why. The code is
`src/validation/stages/verdict.py`; its settings are under `verdict:` in the use
case's config. **Keep this page in step with that file: a change to a gate, its
order or a default is written here in the same commit.**

The screen on Discover is a different, earlier check: a feature is *verified* there
on the screen sample, against `agent.screen_metrics` (docs/usecase_setup.md, "What
the screen gates on"). The verdict judges the features picked for an evaluation
on the full splits: verified ones, and **unmeasured** ones - features with one
value (or none) on every screen row. The screen is a sample, so a rare condition
may meet none of its rows and still occur in the full data; such a feature is not
verified and does not count toward a run's target, but it stays in the pool
("unmeasured on sample") for an evaluation to judge. If it is constant on the full
data too, gate 1 or 2 fails it.

## The four gates, in order

| # | Gate | A feature fails when | Settings |
|---|---|---|---|
| 1 | data quality | the column is unusable: missing in more than `max_missing_rate` of rows, fewer than `min_unique` values, or drifting (PSI above `max_psi`) | `data_quality.*` (only when `data_quality.enabled`) |
| 2 | feature selection | it carries no signal on the target (\|Spearman ρ\| below `target_min_abs`, mutual information below `target_min`), or repeats a column already kept (ρ above `redundancy_max_abs`, normalised MI above `redundancy_max`) | `feature_selection.*` |
| 3 | metric gain | the model with it (base + the feature) does not gain enough over base on **every** verdict metric, on the `verdict.gini_split` split | `verdict.metrics`, `verdict.min_gini_gain`, `verdict.gini_split`, `verdict.require_valid_too` |
| 4 | shap rank | the model keeps it but barely uses it: its mean \|SHAP\| rank is outside the top `max_shap_rank_pct` of the model's columns | `verdict.max_shap_rank_pct`, `verdict.shap_variant` |

A feature passes when no gate fails it. A gate that cannot be measured - a SHAP
rank for a ugboost model, which gives none; a gain when the base + feature model
was not trained - is *not evaluable* and does not fail it.

## Gate 3: which metrics, and how much

The verdict's metrics, each with the least gain it must reach
(`validation.plugins.verdict_metrics`):

1. `verdict.metrics`, when the config sets it - e.g.
   `{aida_accuracy: 0.0, aida_accuracy_deviation: 0.0}`;
2. else the **screen's metrics** - `agent.screen_metrics`, else the model family's
   defaults (ugboost: aida_gini, aida_accuracy, aida_accuracy_deviation, each at 0) -
   with Gini's least gain being `verdict.min_gini_gain` (the evaluation's own bar;
   0.005 by default) and the others' as the screen has them;
3. else **Gini alone**, at `verdict.min_gini_gain`.

A metric's gain is the base + feature model's value minus base's, on
`verdict.gini_split` (test by default). For a metric where lower is better (RMSE,
MAE, accuracy deviation) the gain is its **fall**, so a positive gain is always an
improvement. `capture` is the capture rate at `discovery.capture_percent`.

A feature must reach the least gain on each metric. With `require_valid_too` it
must reach it on valid as well; off by default, because a discovered feature was
picked on valid rows. A metric the evaluation did not measure is skipped; when none
was measured, the gate is not evaluable.

The verdict's metrics are always measured, whatever `analysis.metrics` lists for
the Metrics page.

The run's own choice of screen metrics on Discover does not carry into the
verdict: an evaluation can hold features of several runs, so it follows the config.

## Open or enforced

`run.gates: enforce` (default) stops at the first failed gate: a feature dropped at
selection never reaches a model, so its later gates read *not reached*. With
`run.gates: open` every feature is measured at every gate and nothing is removed -
the diagnostic view; the verdict is advisory.

## The batch

After the features, one call on the batch: **KEEP** when at least one feature
passed, else **TRY A NEW BATCH** - propose different features rather than lower the
thresholds. The note gives how much the batch moved Gini (base + all new features)
and where most failed.

## The table

The verdicts table has, per feature: the verdict, the gate it failed at, each
gate's outcome (PASS, FAIL, not reached, not evaluable), the reasons
("RMSE gain -0.3000 on test (valid +0.0000), below +0.0000"), the Spearman
statistics, the Gini gain and each verdict metric's gain on the judged split
(`<metric>_gain_test`), and the SHAP rank.
