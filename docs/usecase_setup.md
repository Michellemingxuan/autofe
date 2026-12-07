# Setting up a use case: its model, metrics, full-data evaluation and cases

What changes from one use case to another lives in its config,
`configs/<use_case>.yaml` - nothing under `src/` is edited. Start with
`python -m agent.server -c configs/<use_case>.yaml`; the Setup page edits the same
keys. Code is needed only for a metric, statistic or model family that is not
built in, in the use case's own plugins file (section 2).

## Where to edit

| To change | Key in the config | Also on |
|---|---|---|
| the model: family, task, parameters | `model.family`, `model.task`, `model.params` | Setup › Evaluation |
| what it predicts, and a treatment | `data.target`, `data.treatment` | Setup › Model dataset |
| the base model's columns | `features.base` | |
| the data | `data.paths`, `discovery.screen_paths`, `data.id_cols`, `data.id_format` | Setup › Model dataset |
| what the agent is told the task is | `discovery.task_description`, `discovery.task_context_path` | Setup › Task |
| **the metrics a feature is screened on** (Discover) | `agent.screen_metrics` - metric: the gain it must clear | Discover, per run |
| **the metrics on the Metrics page** | `analysis.metrics` (Gini, accuracy, capture always) | Setup › Evaluation |
| the capture rate's top shares | `analysis.capture_rate_percents`, `discovery.capture_percent` | |
| the metric tuning optimises | `model.tuning.metric` | Setup › Evaluation |
| **the metrics the verdict judges on** (Evaluate) | `verdict.metrics` - unset: the screen's (docs/verdict_rules.md) | Setup › Evaluation |
| how complex a feature may be | `agent.max_complexity` | Discover, per run |
| the model's home in the wiki | `agent.wiki.domain` | |
| the target cases, Preliminary results | `discovery.additional_data.target_cases` | Setup › Inference; Preliminary |
| a metric that is not built in | `plugins: [usecases/<use_case>/metrics.py]` | |

Left unset, the metrics follow the model family: a ugboost model measures and
screens on aida_ml_metrics' Gini, accuracy and accuracy deviation; an XGBoost
model on Gini (and capture rate, if `agent.min_capture_gain` is set). What each
key means is in `src/validation/config.py`, beside its default.

## 1. The model family

The screen and the evaluation fit the same family (`model.family`), so a screen
score and a verdict describe the same model.

```yaml
model:
  task: regression
  family: ugboost            # xgboost (default) | ugboost | one the plugins file registers
  num_boost_round: 2400      # ugboost: num_trees, unless params give it
  params:                    # the family's own parameters
    target_treatment: {outcome_amt: treatment_amt}   # ugboost.Data's target_treatment_dict
    algorithm: ugbf
    degrees: [2]
    max_depth: 13
    num_bins: 256
    learning_rate: 0.005
    min_child_num: 500
    objective: squarederror
    uoffset: 0.01
    loffset: 0.01
    constraints:
      - {target: outcome_amt, treatment: treatment_amt, type: concave_ascending, penalty: 0.5,
         treatment_check_points: [2000, 5000, 10000, 20000, 50000, 100000]}
    predict:                 # extra arguments of Model.predict
      treatment_focus_values: {outcome_amt: [2000, 5000, 10000, 20000, 50000, 100000]}
data:
  target: outcome_amt
  treatment: treatment_amt   # kept beside the features, never one
```

ugboost is imported only when used: outside the private environment it says so.
A ugboost model measures and screens on aida_ml_metrics' regression Gini, accuracy
and accuracy deviation (lower is better) by default - built in, no plugins file
needed; `analysis.metrics` and `agent.screen_metrics` override them.
A ugboost model is saved as PMML (`models/<variant>.pmml`); it gives no per-row
contributions, so its features have no SHAP rank.

## 2. The plugins file: metrics, statistics, families

```yaml
plugins: [usecases/<use_case>/metrics.py]   # from the project root
analysis:
  metrics: [lib_gini]       # measured beside Gini and capture, each with its gain; None = all
model:
  tuning: {metric: lib_gini}   # any registered metric
```

```python
# usecases/<use_case>/metrics.py
from validation.plugins import metric, model_family, statistic


@metric("lib_gini", label="Gini (lib)", help="your_metrics_lib regression gini, 10 bins")
def lib_gini(df, true_col, pred_col):
    from your_metrics_lib.regression import gini
    return gini(data=df, label=true_col, score=pred_col, n_bins=10, weight=None, rounding=5,
                binning_type="uniform_population")["gini"]


@metric("lib_accuracy", label="Accuracy (lib)")
def lib_accuracy(df, true_col, pred_col):
    from your_metrics_lib.regression import accuracy
    return accuracy(data=df, label=true_col, score=pred_col, n_bins=10, weight=None, rounding=5,
                    binning_type="uniform_population")["accuracy"]


@statistic("p90_diff", label="P90 difference", format="signed")
def p90_diff(pos, neg):                     # a feature's values: positive group, negative group
    return float(pos.quantile(.9) - neg.quantile(.9))
```

A metric is `fn(df, true_col, pred_col) -> float` on one split; a statistic is
`fn(pos, neg) -> float`; a family is a class with the methods of
`validation.families.ModelFamily`, decorated with `@model_family("name")`. The
frontend reads them all from `/api/plugins`: each metric becomes a "Δ <label>"
column on Metrics results (and in the CSV), each statistic a column on
Preliminary results - with its help as the tooltip and its file named.

### What the screen gates on

```yaml
agent:
  screen_metrics: {lib_accuracy: 0.0, lib_accuracy_dev: 0.0}   # metric -> the gain it must clear
```

A feature is verified on the screen when it gains more than the minimum on each
of these - any registered metric of the model's task, or `capture`. For a metric
registered with `higher_is_better=False` (an error, a deviation) the gain is its
fall. Unset: the model family's own (ugboost: the three aida metrics, each above
0), else Gini and, if `min_capture_gain` is set, capture rate. The Discover
page offers the same choice per run. Built in for every model: accuracy and
accuracy deviation (how unevenly the error is spread across score deciles, each
decile's miss over the overall mean - lower is better);
for a regression also RMSE, MAE, R².

## 3. Evaluation on the full data in BigQuery

The screen stays local, on its sample. With the warehouse on, an evaluation
writes each chosen feature as one BigQuery query, checks it, and builds it over
the full data:

1. a model call translates the feature - its `build()`, its sources' linkage,
   its aggregates - into SQL over `base` (the ids) and the tables named below;
2. the SQL runs on `check_rows` screen ids (uploaded with `load_df_to_bq`) and
   must give the values the screen computed, id by id; a draft that does not goes
   back with the rows that differ, up to `max_attempts`;
3. the checked SQL runs over every id of the split tables: a table in `dataset`,
   then `EXPORT DATA` to `bucket` in CSV shards, combined (`combine_csv_shards`);
4. the file is downloaded and joined onto the local splits by id; the model trains
   here.

```yaml
agent:
  warehouse:
    enabled: true
    billing_project: <billing project>
    dataset: <project>.<dataset>            # where feature tables are made
    splits: {train: <project>.<dataset>.train_table,
             valid: <project>.<dataset>.oos_table,
             test:  <project>.<dataset>.oot_table}
    sources: {payments: <project>.<dataset>.<payments table>, ...}   # by the names features use
    id_column: cust_id_new                      # the id in the split tables
    bucket: gs://<bucket>/<prefix>/features
    tools_path: /path/to/your/tools            # holds bq_to_gcs.py and gcs_data_manager
    max_gb: 500                                 # refuse a query that would scan more
```

The checked SQL is kept per feature (`<run_dir>/warehouse/`, and the evaluation's
`sql/<column>.sql` with every draft in `sql/<column>.attempts.json`): a feature
is translated once, until its code or the tables change. Progress shows in the
evaluation's log (`sql_checked` per draft).

## 4. The cases on Preliminary results

```yaml
discovery:
  additional_data:
    target_cases:
      event_column: default_dt              # optional; unset: each case's last row
      compare: [credit_loss_prob]           # optional: the columns compared with at first
```

Preliminary results come first under Evaluate and need no evaluation; nothing on
the page needs setting first. Pick features from the pool. Positive: the target
cases, each feature computed on their histories as an evaluation would (kept per
feature, until its code or the cases' files change). Negative: as many customers
of the screen sample as there are cases (24 cases, 24 non-cases), that are not a
case (binary: all their rows target 0), with the values the screen computed - a
customer and a date read back out of the model id by `id_template`, so a non-case
has rows over time too. Each case is paired with a non-case.

The page shows every registered statistic per series and, over the days before
the event, one case beside its paired non-case (stepping through the pairs) or
each group's median per bin. Compare with any numeric column of the dataset - a
score the model data already carries, such as `credit_loss_prob` - added on the
page; each feature and each compared column can be shown or hidden. Normalised,
every series is in the non-cases' standard deviations from their mean, so a
feature and a score read on one axis.

## 5. On the Setup page

Everything above can also be set on the Setup page, without editing the YAML:
**Evaluation pipeline** has the model family, task, treatment column, the model
parameters as YAML, tuning, the plugins files and the metrics measured (the
choices are what is registered); **Full data (BigQuery)** has the warehouse; and
**Target cases** the cases' files.
A change is saved only if the config it makes validates.
