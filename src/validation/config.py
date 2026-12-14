"""Typed configuration objects, loaded from YAML.

Every stage reads its settings from one of the nested dataclasses below, so a run
is fully described by a single config file plus the input data.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # a relative plugins path is from here


def _subset(cls, payload: Optional[Dict[str, Any]]):
    """Build a dataclass from a dict, ignoring unknown keys but reporting them."""
    payload = dict(payload or {})
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown config key(s): {unknown}")
    return cls(**payload)


@dataclass
class RunConfig:
    name: str = "run"
    output_dir: str = "outputs"
    seed: int = 42
    n_jobs: int = -1               # process-level parallelism for stages
    backend: str = "loky"          # joblib backend: loky | threading | sequential
    log_level: str = "INFO"
    gates: str = "open"
    # ^ open    : every gate measures and reports, but nothing is removed. Each candidate
    #             is carried through all four stages so you can watch where it stands.
    #             Costs more compute - every candidate gets a model.
    #   enforce : gates act. Failing features are dropped and never reach later stages,
    #             which is what makes the pipeline usable as an automatic filter.


@dataclass
class MissingIndicatorConfig:
    """Add a 0/1 column recording where a feature was missing.

    Worth enabling when missingness is itself informative rather than incidental -
    a ratio undefined because its denominator is zero, a field only populated for
    one product. The value is unknown either way, but *that* it is unknown can
    carry signal, and a NaN alone throws that away.

    Indicators are derived after sentinels and infinities have been converted, so
    they capture every route to missing rather than only literal nulls.
    """
    enabled: bool = False
    scope: str = "candidates"        # candidates | all
    min_missing_rate: float = 0.01   # skip columns barely ever missing
    suffix: str = "_is_missing"
    treat_as: str = "new"
    # ^ new    : indicators are candidates in their own right, which is usually
    #            right - the incumbent model did not carry them either.
    #   source : an indicator joins whichever list its source column is in, for
    #            when the incumbent model already had these flags.


@dataclass
class DataConfig:
    paths: Dict[str, str] = field(default_factory=dict)
    # ^ {train: ..., valid: ..., test: ...} - the split, made once by the dataset's
    #   prepare step and read exactly as written. The pipeline never re-splits.
    format: str = "auto"           # auto | parquet | csv | pickle
    target: str = "y"
    weight_col: Optional[str] = None
    # A column beside the features that a model family needs - ugboost's treatment
    # (validation.families); never a feature.
    treatment: Optional[str] = None
    # A use case with no model dataset: only the target cases (their rows and wiki
    # case pages). Features are built on the cases, and only the analyses that need
    # no model are offered (agent.analyses).
    no_model: bool = False
    id_cols: List[str] = field(default_factory=list)
    # How the id encodes its parts - the join keys and the as-of date - in words
    # a reader (the model agent, say) can act on.
    id_format: str = ""
    missing_values: List[float] = field(default_factory=lambda: [-9999])
    missing_indicators: MissingIndicatorConfig = field(default_factory=MissingIndicatorConfig)

    def __post_init__(self):
        if isinstance(self.missing_indicators, dict):
            self.missing_indicators = _subset(MissingIndicatorConfig, self.missing_indicators)


@dataclass
class FeatureConfig:
    """Which columns are the incumbent set and which are under evaluation."""
    base: List[str] = field(default_factory=list)
    new: List[str] = field(default_factory=list)
    base_prefix: Optional[str] = None   # infer base cols by prefix instead of listing
    new_prefix: Optional[str] = None
    exclude: List[str] = field(default_factory=list)


@dataclass
class DataQualityConfig:
    enabled: bool = False
    by_col: Optional[str] = None        # period column for stability (e.g. month)
    reference_period: Optional[str] = None   # period the others are compared against
    max_missing_rate: float = 0.99
    min_unique: int = 2
    max_psi: float = 0.25               # population stability index a feature may not exceed
    drop_failed: bool = False           # remove failing features before selection

    # Distribution consistency across the splits: is a variable shaped the same way
    # in valid/test as it is in train? Distinct from the period stability above,
    # which compares `by_col` periods and is still the unported AIME check.
    distribution_check: bool = True
    distribution_reference: str = "train"   # split the others are compared against
    distribution_bins: int = 10


@dataclass
class SpearmanConfig:
    enabled: bool = True
    target_min_abs: float = 0.0         # drop new feature if |rho| w/ target below
    redundancy_max_abs: float = 1.01    # drop if |rho| w/ a kept feature above


@dataclass
class MutualInfoConfig:
    enabled: bool = True
    bins: int = 20                      # quantile bins for the histogram estimator
    target_method: str = "histogram"    # histogram | sklearn
    target_min: float = 0.0             # min MI (nats) vs target
    redundancy_max: float = 1.01        # max normalized MI vs a kept feature
    redundancy_stat: str = "max"        # max | mean
    # ^ aggregates MI across many features for the *reported* redundancy column and the
    #   mrmr ranking. The drop gate always uses max: being a near-copy of one incumbent is
    #   what makes a candidate redundant, and a mean over a large pool would hide it.
    #   Use `mean` when ranking with mrmr against a large incumbent set.
    pairwise_against: str = "all"       # all | base | new


@dataclass
class FeatureSelectionConfig:
    enabled: bool = True
    sample_size: Optional[int] = 200_000  # rows sampled for correlation/MI
    on_split: str = "train"
    chunk_size: int = 25                  # new features per parallel task
    ranking: str = "spearman"             # spearman | mi | mrmr - the order candidates are
    # considered in. Order matters: the greedy redundancy screen keeps whichever member of a
    # correlated cluster it reaches first. `mrmr` re-scores after every pick, trading relevance
    # to the outcome against redundancy with what is already in the set.
    spearman: SpearmanConfig = field(default_factory=SpearmanConfig)
    mutual_info: MutualInfoConfig = field(default_factory=MutualInfoConfig)

    def __post_init__(self):
        if isinstance(self.spearman, dict):
            self.spearman = _subset(SpearmanConfig, self.spearman)
        if isinstance(self.mutual_info, dict):
            self.mutual_info = _subset(MutualInfoConfig, self.mutual_info)


@dataclass
class StoreConfig:
    """Where trained models are kept (validation.model_store): the models folder, or -
    ``uri`` set - a GCS bucket, for models too big to keep locally (ugboost with
    thousands of trees). Private environment only."""
    uri: str = ""                      # gs://<bucket>/<prefix>; empty: the models folder
    tools_path: Optional[str] = None   # the folder with the upload_to_gcs tool and gcs_data_manager
    module: Optional[str] = None       # the tool's module name; None: found in tools_path


@dataclass
class TuningConfig:
    """Random search over XGBoost hyperparameters, scored on the valid split.

    ``mode`` is the choice that matters for a champion/challenger comparison:

      shared        tune once on ``tune_on``, then give every variant the same
                    hyperparameters. The Gini difference between variants is then
                    attributable to the feature sets alone.
      per_variant   tune every variant separately. Each feature set gets its best
                    shot, which is fairer to a challenger whose optimum genuinely
                    differs - at the cost of mixing tuning luck into the gap.
    """
    enabled: bool = False
    mode: str = "shared"              # shared | per_variant
    tune_on: str = "base_plus_new"    # variant tuned when mode=shared
    n_trials: int = 20
    metric: str = "adj_gini"          # the only implemented objective; validated below
    seed: Optional[int] = None        # defaults to run.seed
    search_space: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    task: str = "regression"            # regression | binary
    # The model family the screen and the evaluation both fit (validation.families):
    # xgboost, ugboost, or one a use case registers in its plugins file. `params`
    # are that family's own.
    family: str = "xgboost"
    params: Dict[str, Any] = field(default_factory=dict)
    num_boost_round: int = 500
    early_stopping_rounds: Optional[int] = 50
    verbose_eval: int = 0
    variants: List[str] = field(default_factory=lambda: ["base", "base_plus_new"])
    # variants: base | base_plus_new | new_only | leave_one_in | leave_one_out
    # Named sets of new features to add to base together, one variant each
    # (combo__<name>): e.g. {pay_and_recency: [pay_to_spend_90d, days_since_pay]}.
    combinations: Dict[str, List[str]] = field(default_factory=dict)
    # The new features leave_one_in trains alone (base + it); None: every one. A
    # feature named only in a combination is then trained only with its group.
    single: Optional[List[str]] = None
    save_models: bool = True
    # Keep the base variant here, and reuse it while its data and settings are
    # unchanged (validation.stages.base_cache) - the agent's evaluations set it.
    base_cache_dir: Optional[str] = None
    threads_per_model: Optional[int] = None  # None -> divide cores across variants
    tuning: TuningConfig = field(default_factory=TuningConfig)
    # Keep the models in a GCS bucket instead of the models folder (validation.model_store).
    store: StoreConfig = field(default_factory=StoreConfig)

    def __post_init__(self):
        if isinstance(self.tuning, dict):
            self.tuning = _subset(TuningConfig, self.tuning)
        if isinstance(self.store, dict):
            self.store = _subset(StoreConfig, self.store)


@dataclass
class ShapConfig:
    enabled: bool = True
    sample_size: int = 20_000
    on_split: str = "test"
    chunk_size: Optional[int] = None


@dataclass
class AnalysisConfig:
    metrics_on: List[str] = field(default_factory=lambda: ["train", "valid", "test"])
    capture_rate_percents: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.10])
    comparison_capture_percents: List[float] = field(default_factory=lambda: [0.05])
    # ^ which capture rates reach the comparison table and the report. Every percent in
    #   capture_rate_percents is still written to metrics_by_variant_split.csv; this
    #   only picks the headline one(s), since each adds a column per split.
    accuracy_bins: int = 10
    include_accuracy: bool = False
    # ^ calc_accuracy is a decile calibration measure, not classification accuracy, and
    #   it is dominated by sampling noise on small splits: with ~44 events a perfectly
    #   calibrated model scores ~0.75 +/- 0.11. Still written to
    #   metrics_by_variant_split.csv; this only controls the comparison table.
    baseline_variant: str = "base"      # variant that gini gain is measured against
    # The registered metrics (validation.plugins) computed beside Gini and capture -
    # a use case's own included - each with its gain over base; None = all of them.
    # The results page shows these first.
    metrics: Optional[List[str]] = None
    shap: ShapConfig = field(default_factory=ShapConfig)

    def __post_init__(self):
        if isinstance(self.shap, dict):
            self.shap = _subset(ShapConfig, self.shap)


@dataclass
class VerdictConfig:
    """Thresholds for the four gates a proposed feature has to clear.

    Test is the hold-out and the only evidence about a proposed feature. Valid
    is a tool: it tunes hyperparameters, stops training, and gives the discovery
    screen its feedback. That division is what makes the test number mean
    something, and it decides the default below.
    """
    enabled: bool = True
    gini_split: str = "test"            # split the metric gains are judged on
    min_gini_gain: float = 0.005        # below this, the feature did not move the model
    # The metrics a feature must gain on, each with the least gain - any registered
    # metric of the task, or "capture" (an error's gain is its fall), e.g.
    # {aida_accuracy: 0.0, aida_accuracy_deviation: 0.0}. None: the screen's
    # (agent.screen_metrics, else the model family's), Gini's least gain being
    # min_gini_gain; with neither, Gini alone (validation.plugins.verdict_metrics).
    metrics: Optional[Dict[str, float]] = None
    # Off, because valid is machinery rather than evidence. A discovered feature
    # was *selected* on valid rows, so requiring a valid gain asks it to repeat
    # the thing it was picked for - a gate that cannot fail for the reason it
    # exists. It stays meaningful for hand-declared candidates, which discovery
    # never touched, so one flag would mean two different things depending on
    # where the candidate came from. Set it True only for a run with no
    # discovery, where valid really is an independent second look.
    require_valid_too: bool = False
    max_shap_rank_pct: float = 0.5      # must land in the top half by mean |SHAP|
    shap_variant: str = "base_plus_new"
    # ^ the model whose SHAP ranking the gate reads. "leave_one_in" reads each
    #   feature's own model (base + it), ranked among base - for runs without a
    #   model holding every candidate together, such as the agent's evaluations.


@dataclass
class LLMConfig:
    """Which model discovery asks, and how patient to be with it.

    Model choice is configuration, not environment: it belongs in the run's YAML
    where git tracks it, so a finished run says what produced it. Only the
    credential lives in .env.
    """
    backend: str = "openai"           # openai | safechain
    model: str = "gpt-4o-mini"        # an openai name, or a safechain key
    reasoning_effort: Optional[str] = None
    # ^ minimal | low | medium | high. Sent to reasoning models only (gpt-5 and up,
    #   the o-series) - gpt-4.1 and gpt-4o reject it, so for them it is ignored.
    #   None: low - a reasoning model's own default (medium) spends far longer per
    #   call, and discovery makes dozens of calls (agent.llm.model_settings).
    verbosity: Optional[str] = None
    # ^ low | medium | high: how long gpt-5's answers run; None leaves the model's.
    system_prompt: str = ""
    # Calls stall rather than slow down: a call still running at stall_retry_s is
    # re-issued, and timeout_s stays generous enough that the retry can outlast a
    # stall that does resolve. See discovery/llm.py. Left at these defaults, a
    # reasoning model (gpt-5 ...) gets 360s and 150s (agent.llm.timeouts).
    timeout_s: float = 7200.0
    stall_retry_s: float = 40.0
    max_attempts: int = 3
    backoff_s: float = 5.0


@dataclass
class ScopeConfig:
    """One scope: the variable lists of the tables data may be pulled from."""
    # Variable lists in additional_data.dir matching this pattern, and any listed
    # in paths, wherever they are: CSV exports with NAME, TABLE NAME, DESCRIPTION,
    # TYPE and the model-use flags.
    glob: Optional[str] = None
    paths: List[str] = field(default_factory=list)
    # The user's own guidance on the scope - which tables to prefer, what a
    # flag means, what is off limits.
    notes_paths: List[str] = field(default_factory=list)
    description: str = ""             # what the scope is, for the agent
    sql_dialect: str = "BigQuery"     # what its SQL is written in


@dataclass
class TargetCasesConfig:
    """The cases the analyst cares about, scored at inference (agent.infer): their
    rows, shaped like the model database, and their own histories.

    ``dir`` holds them. ``rows`` is the file of the cases' rows; each source of the
    additional data has the cases' history of it, in the same format, under the
    source's own file name in ``dir`` (spends.parquet for spends) - or where
    ``sources`` says. Paths are as given, or names inside ``dir``. The rows carry no
    model id: ``id_template`` builds it from their columns, in the form the model
    id has - ``{customer_id}`` takes the column as is, ``{trans_dt:%Y%m%d}``
    formats a date - so the linkage and feature scripts read it as they read a
    model id."""
    dir: Optional[str] = None
    rows: Optional[str] = None
    # The model id from its parts, as cust_id_new is built: the customer id, the
    # transaction date and the sequence number that tells a day's transactions apart.
    id_template: Optional[str] = "{cust_id}_{trans_dt:%Y%m%d}_{lseq_nbr}"
    # A case is every row of one value of this column (a customer), in the order
    # of time_column; both default to the template's first column and first date.
    case_column: Optional[str] = None
    time_column: Optional[str] = None
    sources: Dict[str, str] = field(default_factory=dict)
    # The inference page's first flag rule: each model flags a row in its own top
    # share of test scores (the page can change it).
    flag_top: float = 0.05
    # The Preliminary page (agent.preliminary): the cases are the positive group,
    # up to ``negatives`` non-case customers of the screen sample the negative one
    # (binary: all their rows target 0). A case's rows line up on the days before
    # its event - ``event_column``, a date of the cases' rows (None: each case's last
    # row) - and the features are compared with the scores the cases already carry
    # (``compare``: cdss, tsr ...; the screen files' own, for the negatives).
    event_column: Optional[str] = None
    compare: List[str] = field(default_factory=list)
    negatives: int = 2000


@dataclass
class AdditionalDataConfig:
    """Data beyond the model database: the extra sources, how each joins to the
    model ids, and the CAS scope data may be requested from.

    The discovery pipeline lists ``schema_paths`` in its prompt when ``enabled``.
    The model agent works from ``dir``: a source is <name>.parquet|csv (or a
    parquet folder) beside <name>_data_sample.json (or <name>.json), the format
    {column: [description, [sample values]]}; a sample JSON alone is listed as
    schema only."""
    enabled: bool = False
    name: str = "additional data resource"
    description: str = ""
    schema_paths: List[str] = field(default_factory=list)
    dir: Optional[str] = None
    # Confirmed linkage, one <source>.py per source, reused across runs.
    linkage_dir: Optional[str] = None
    # The scopes data may be requested from, by keyword - "CAS", say. A
    # request within a scope is SQL over its tables,
    # checked against its variable lists; one beyond every scope describes the
    # data it needs instead.
    scopes: Dict[str, "ScopeConfig"] = field(
        default_factory=lambda: {"CAS": ScopeConfig(glob="*_flagged.csv")})
    # The cases scored at inference, base against base + new features.
    target_cases: "TargetCasesConfig" = field(default_factory=lambda: TargetCasesConfig())

    def __post_init__(self):
        if isinstance(self.target_cases, dict):
            self.target_cases = _subset(TargetCasesConfig, self.target_cases)
        self.scopes = {str(name): _subset(ScopeConfig, v) if isinstance(v, dict) else v
                       for name, v in (self.scopes or {}).items()}


@dataclass
class DiscoveryConfig:
    """Propose candidate features, then screen them on a small sample.

    The screen is deliberately cheap and approximate: a generation loop needs a
    signal every round, while the real decision is made later by leave_one_in
    and the verdict gates over the full splits.
    """
    enabled: bool = False
    strategy: str = "caafe"           # caafe | elfgym | ferg | featllm | promptfe
    task_description: str = ""        # what the dataset is, in domain terms
    # Domain background for the task - how the score is used, what the incumbent
    # model leans on, which quantities must not be mixed. Fed to the proposer as
    # its own block. Inline for a line or two; a path when it is a page, or when
    # it must stay out of the repository.
    task_context: str = ""
    task_context_path: Optional[str] = None
    additional_data: AdditionalDataConfig = field(default_factory=AdditionalDataConfig)

    # Each round asks for a batch and screens it one feature at a time, folding
    # every outcome into the history the next round sees.
    batch_size: int = 4

    # --- stopping rule ----------------------------------------------------
    # max_rounds always applies; the rest end a run early when continuing cannot
    # help. One round by default: propose a batch, screen it, stop. Raise it to
    # let the proposer react to its own feedback.
    max_rounds: int = 1
    target_features: Optional[int] = None   # stop once this many are worth keeping
    patience: Optional[int] = None          # stop after N rounds that kept nothing
    max_candidates: Optional[int] = None    # hard cap on proposals screened

    # Which metric the screen scores with. Kept separate from the analysis
    # metrics on purpose: the screen needs one cheap number for feedback, while
    # analysis reports the whole bundle.
    metric: str = "adj_gini"          # adj_gini | capture_rate
    capture_percent: float = 0.05     # used when metric is capture_rate

    # What the screen forwards to the expensive stages.
    #
    # None (the default) forwards every candidate that RAN, filtering only the
    # broken ones. That is deliberate: the screen's delta comes from one small
    # held-out sample, so for a feature a boosted model can already approximate
    # it is noise-dominated and lands negative about half the time. Filtering on
    # it would discard good features by coin flip before leave_one_in and the
    # verdict gates - the stages that exist to decide - ever saw them.
    #
    # Set a number to pre-filter anyway, e.g. to cap how many candidates reach
    # the expensive stages on a large batch.
    min_delta: Optional[float] = None
    # The rows the screen fits each proposal on and scores it on:
    #   splits : fit on the train split, score on the valid split, as prepared
    #   files  : fit and score on samples the prepare step drew from train and
    #            valid, in the same format as the splits, at screen_paths
    #            {train: ..., valid: ...} - e.g. class-balanced when positives
    #            are rare
    # Scoring on valid rows means the proposer's feedback comes from valid, so
    # valid stops being an independent check on what it proposes; test still is.
    # To keep valid independent, sample both files from disjoint rows of train.
    screen_data: str = "splits"
    screen_paths: Dict[str, str] = field(default_factory=dict)
    # Boosting rounds of the screen's fit, for a family that stops early on valid
    # (xgboost). One that trains a fixed number (ugboost) fits model.num_boost_round
    # on the screen too - the evaluation's model exactly.
    screen_boost_rounds: int = 200
    # What the columns mean. Without this a proposer sees "X36" and can only
    # guess; with it, real-world knowledge becomes usable, which is the whole
    # premise of an LLM proposing features at all. Either inline, or a JSON file
    # of {column: description}.
    column_descriptions: Dict[str, str] = field(default_factory=dict)
    column_descriptions_path: Optional[str] = None
    # Which columns are coded categories rather than measurements, so the prompt
    # shows their levels instead of a meaningless range. Declare whichever list
    # is shorter: a clinical table is mostly coded categories with a dozen real
    # measurements, so naming the 12 continuous ones beats naming 99 categorical.
    categorical_columns: List[str] = field(default_factory=list)
    # None means "not declared"; an empty list means "no column is continuous",
    # which is a real declaration - a permissions table is 86 binary flags and
    # every one of them must be shown as levels rather than a range.
    continuous_columns: Optional[List[str]] = None

    # The example rows shown to the proposer: a CSV in the same format as the
    # splits plus a `batch` column, written by the dataset's prepare step and
    # clustered per class on train so the rows cover the table and every class
    # appears (see preprocessing/shots.py).
    # Round r shows batch r, so successive rounds see different rows.
    few_shot_path: Optional[str] = None
    # Shot categories the user adds after the clustering shots, in order: one
    # markdown file each, with sections for the context, the ids, and whether
    # every run sees the same examples or rotates through them by batch. See
    # agent/tools/shots.py.
    shot_spec_paths: List[str] = field(default_factory=list)
    # A running record of every proposal across discovery runs: its code, the
    # screen's score, and the final verdict with the reason - accepted as a
    # candidate, or rejected at which gate and why. Each run reads it into the
    # prompt, so an idea already judged is not proposed again, and appends its
    # own proposals once the verdict is in. Round numbers continue from it, and
    # so does the rotation through few_shot_path's batches. Accepted features
    # stay candidates: the incumbent set never changes. Unset, a run starts with
    # no memory; delete the file to start a fresh study.
    history_path: Optional[str] = None
    # A candidate whose largest magnitude exceeds this multiple of its own 99th
    # percentile is rejected before it can reach a model. See discovery/guards.py.
    spike_factor: float = 1000.0
    # Screen-level redundancy limit. None inherits
    # feature_selection.spearman.redundancy_max_abs, so the screen enforces the
    # rule the gate will apply rather than a second, divergent one.
    redundancy_max_abs: Optional[float] = None
    llm: LLMConfig = field(default_factory=LLMConfig)

    def __post_init__(self):
        if isinstance(self.additional_data, dict):
            self.additional_data = _subset(AdditionalDataConfig, self.additional_data)
        if isinstance(self.llm, dict):
            self.llm = _subset(LLMConfig, self.llm)


@dataclass
class TimeoutsConfig:
    """The time limits on the model agent's scripts, in seconds. Its model calls
    are limited by agent.llm.timeout_s and stall_retry_s (LLMConfig)."""
    # A feature or probe on the screen rows - a sample of the model data:
    # vectorised code takes seconds, so a long run means a loop over rows.
    screen_s: float = 120.0
    # Slower than this on the screen rows, a script is told to vectorise (a hint,
    # not a limit).
    slow_script_s: float = 30.0
    # A linkage inside a run: the screen ids against the whole source.
    linkage_s: float = 1800.0
    # Evaluate: each linkage and feature on all three full splits - every id
    # against the whole extract.
    eval_s: float = 86400.0


@dataclass
class ChecksConfig:
    """The model agent's cheap checks on a feature, before the screen's fit
    (agent.checks). Each is read off the screen rows in milliseconds, so a feature
    the model already has, or one with no new signal, is told so without a fit.
    None turns a check off."""
    # C0 - seen before: a feature whose values rank-correlate at least this much
    # with an earlier one, on the screen rows they share, is refused. High on
    # purpose: a 30-day and a 90-day sum of the same events can correlate above
    # 0.95 and are still different features.
    same_values: float = 0.99
    # C0 - a description this close (word-overlap cosine, 0-1) to an earlier
    # feature's must say what differs before it is built.
    same_meaning: Optional[float] = 0.6
    # C1 - redundancy with the model: the largest |Spearman rho| between the
    # feature and any one model column. Above this it is a near-copy.
    max_model_rho: Optional[float] = 0.9
    # ... unless C2 says otherwise: a feature the model columns explain but whose
    # residual correlation reaches this is still fitted. The model has the
    # columns, not the shape - a ratio of two of them, say, is monotone in both
    # yet can carry what the model misses.
    keep_if_residual_rho: Optional[float] = 0.05
    # C2 - signal: the variable Gini, |2·AUC - 1| of the feature alone as a score
    # for y on the screen rows. Information only by default (None): it is recorded
    # and shown, and every feature still gets the screen's fit. A number makes it a
    # gate. (min_residual_rho, the residual correlation it replaced, is ignored.)
    min_variable_gini: Optional[float] = None
    min_residual_rho: Optional[float] = None


@dataclass
class WikiConfig:
    """The idea engines' wiki (agent.wiki, wiki/ at the repo's root): which domain the
    model belongs to, and how much it reads of the others."""
    # The model's home: a subdomain of wiki/domains - <domain>/<subdomain>, e.g.
    # credit_risk/cdss_us_sbs (the domains: underwriting,
    # credit_risk, fraud, marketing). Every other subdomain is a
    # cross-domain. None: every one is.
    domain: Optional[str] = None
    # A cross-domain's single cases: summary - closed, its cases/summary.md says
    # what they teach together; open - readable like the home domain's.
    cross_domain_cases: str = "summary"
    # Where a run's reviewed cases come from (Discover's "draw it from reviewed
    # cases"): one <domain>/<subdomain> of wiki/domains - a case of any other is
    # refused. None: the model's home (``domain``); with no home, no cases.
    case_domain: Optional[str] = None


@dataclass
class WarehouseConfig:
    """Evaluation on the full data in BigQuery (agent.warehouse): the screen stays
    local on its sample; an evaluation has each feature written as BigQuery SQL over
    the full tables - checked against its screened values first - exported to GCS,
    downloaded, and trained on here. Private environment only."""
    enabled: bool = False
    backend: str = "bigquery"          # bigquery | a stand-in registered for tests
    billing_project: str = ""          # the project BigQuery bills
    dataset: str = ""                  # where feature tables are made: <project>.<dataset>
    # The model splits' tables - train, valid (out of sample), test (out of time) -
    # and the additional sources' tables, by the names the feature code uses.
    splits: Dict[str, str] = field(default_factory=dict)
    sources: Dict[str, str] = field(default_factory=dict)
    id_column: Optional[str] = None    # the id in the split tables; None: data.id_cols[0]
    bucket: str = ""                   # gs://<bucket>/<prefix> the exports go to
    # The folder holding bq_to_gcs.py and the gcs_data_manager package (the analyst's
    # tools), if they are not importable already.
    tools_path: Optional[str] = None
    max_attempts: int = 4              # SQL drafts per feature before it is given up
    check_rows: int = 2000             # screen ids the SQL is checked on, against its screened values
    tolerance: float = 1e-6            # |sql - screened| allowed (relative to the scale)
    # Share of the checked ids allowed to differ: the warehouse's tables and the local
    # sample the screen ran on can disagree on a few source rows, which no SQL fixes.
    max_differ: float = 0.005
    max_gb: Optional[float] = None     # refuse a query that would scan more (dry run first)


@dataclass
class AgentConfig:
    """The model agent: what only it uses - how its code runs, what a direction
    aims for, its screen gates, its model and its time limits.

    The data it works on is described where the discovery pipeline reads it too:
    the id format under data, the screen files, descriptions, shots and the
    additional data (sources, linkage, CAS scope) under discovery.
    """
    # Where feature code runs, by default - each run may choose. pandas is faster on
    # one machine; spark reads a source in pieces and spills to disk, for data that
    # does not fit in memory.
    engine: str = "pandas"            # pandas | spark
    # Where linkage code runs. pandas by default: on one machine it is faster -
    # Spark pays a JVM start per script and a hop between Python and Java. spark
    # when a source does not fit in memory (it spills to disk). A confirmed
    # linkage records its engine and always reruns on it.
    linkage_engine: str = "pandas"    # pandas | spark
    # Settings for the local SparkSession each script starts (spark.driver.memory ...).
    spark_conf: Dict[str, str] = field(default_factory=lambda: {
        "spark.driver.memory": "8g", "spark.sql.shuffle.partitions": "64"})
    max_intents: int = 10             # K: the results a direction aims for
    # Ideas come in rounds of at most this many: a round's proposals stop when its
    # ideas are used, and the next round is asked for, knowing what worked. A large
    # K is reached in several rounds, not in one long list.
    ideas_per_round: int = 10
    # A mixed run splits its K intents across levels by random sampling, each
    # level drawn with these probabilities by priority: L2 (when a linked source
    # is allowed) > L1 > L3. Must be decreasing.
    level_weights: List[float] = field(default_factory=lambda: [0.5, 0.3, 0.2])
    # The analyst's gates on the screen: a feature is verified when its Gini
    # gain is above min_gini_gain and, if set, its gain in capture rate (at
    # discovery.capture_percent) is above min_capture_gain.
    min_gini_gain: float = 0.0
    min_capture_gain: Optional[float] = None
    # Or the screen's main metrics by name, each with the gain it must clear - any
    # registered metric of the task (an error's gain is its fall) and "capture";
    # e.g. {aida_accuracy: 0.0, rmse: 0.0}. None: Gini and capture, as above.
    screen_metrics: Optional[Dict[str, float]] = None
    # The most complex a feature may be, by its construction (agent.complexity):
    # simple | moderate | complex (None: no limit). Discover can change it per run.
    max_complexity: Optional[str] = None
    # The time limits on its scripts; the model calls' are in llm.
    timeouts: "TimeoutsConfig" = field(default_factory=lambda: TimeoutsConfig())
    # The cheap checks on a feature (C0-C2), before the screen's fit.
    checks: "ChecksConfig" = field(default_factory=lambda: ChecksConfig())
    # The model's history: a markdown document of the variables earlier
    # generations used, tried or dropped, and why (agent.model_history). C0 checks
    # new features against it; the brief lists it.
    model_history: Optional[str] = None
    # Every model call - its input, output, tokens and time - in one SQLite file
    # (agent.llm_trace). None: <run_dir>/llm_traces.db.
    trace_db: Optional[str] = None
    max_turns: int = 200              # model calls per run, a backstop
    run_dir: str = "outputs/agent"
    llm: LLMConfig = field(default_factory=LLMConfig)
    # Models offered as a per-run choice, besides llm.model (the default).
    models: List[str] = field(default_factory=list)
    wiki: WikiConfig = field(default_factory=WikiConfig)
    warehouse: WarehouseConfig = field(default_factory=WarehouseConfig)

    def __post_init__(self):
        if isinstance(self.warehouse, dict):
            self.warehouse = _subset(WarehouseConfig, self.warehouse)
        if isinstance(self.wiki, dict):
            self.wiki = _subset(WikiConfig, self.wiki)
        if self.wiki.cross_domain_cases not in ("summary", "open"):
            raise ValueError("agent.wiki.cross_domain_cases must be summary|open, "
                             f"got {self.wiki.cross_domain_cases!r}")
        area = (self.wiki.case_domain or "").strip("/")
        if area and area.count("/") != 1:
            raise ValueError("agent.wiki.case_domain must be one subdomain, <domain>/<subdomain> "
                             f"(e.g. credit_risk/cdss_us_sbs), got {self.wiki.case_domain!r}")
        if isinstance(self.llm, dict):
            self.llm = _subset(LLMConfig, self.llm)
        if self.llm.reasoning_effort not in (None, "minimal", "low", "medium", "high"):
            raise ValueError("agent.llm.reasoning_effort must be minimal|low|medium|high, "
                             f"got {self.llm.reasoning_effort!r}")
        if self.llm.verbosity not in (None, "low", "medium", "high"):
            raise ValueError(f"agent.llm.verbosity must be low|medium|high, got {self.llm.verbosity!r}")
        if isinstance(self.timeouts, dict):
            self.timeouts = _subset(TimeoutsConfig, self.timeouts)
        if isinstance(self.checks, dict):
            self.checks = _subset(ChecksConfig, self.checks)


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    data_quality: DataQualityConfig = field(default_factory=DataQualityConfig)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    verdict: VerdictConfig = field(default_factory=VerdictConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    # A use case's own model families, metrics and group statistics: python files,
    # from the project root (validation.plugins).
    plugins: List[str] = field(default_factory=list)
    # The analyses its evaluation runs, by name (agent.analyses: comparison,
    # metrics, segments, inference); None: those its task fits.
    analyses: Optional[List[str]] = None

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Config":
        payload = copy.deepcopy(payload or {})
        cfg = cls(
            run=_subset(RunConfig, payload.pop("run", None)),
            data=_subset(DataConfig, payload.pop("data", None)),
            features=_subset(FeatureConfig, payload.pop("features", None)),
            discovery=_subset(DiscoveryConfig, payload.pop("discovery", None)),
            data_quality=_subset(DataQualityConfig, payload.pop("data_quality", None)),
            feature_selection=_subset(FeatureSelectionConfig, payload.pop("feature_selection", None)),
            model=_subset(ModelConfig, payload.pop("model", None)),
            analysis=_subset(AnalysisConfig, payload.pop("analysis", None)),
            verdict=_subset(VerdictConfig, payload.pop("verdict", None)),
            agent=_subset(AgentConfig, payload.pop("agent", None)),
            plugins=list(payload.pop("plugins", None) or []),
            analyses=(None if payload.get("analyses") is None else list(payload.pop("analyses"))),
        )
        payload.pop("analyses", None)
        if payload:
            raise ValueError(f"unknown top-level config section(s): {sorted(payload)}")
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def gates_enforced(self) -> bool:
        return self.run.gates == "enforce"

    def validate(self) -> None:
        if self.discovery.enabled:
            if self.discovery.additional_data.enabled and not self.discovery.additional_data.schema_paths:
                raise ValueError("discovery.additional_data.schema_paths is required when "
                                 "discovery.additional_data.enabled is true")
            if self.discovery.llm.backend not in ("openai", "safechain"):
                raise ValueError("discovery.llm.backend must be openai|safechain, "
                                 f"got {self.discovery.llm.backend!r}")
            if self.discovery.screen_data not in ("splits", "files"):
                raise ValueError("discovery.screen_data must be splits|files, "
                                 f"got {self.discovery.screen_data!r}")
            if (self.discovery.screen_data == "files"
                    and sorted(self.discovery.screen_paths) != ["train", "valid"]):
                raise ValueError("discovery.screen_data=files needs discovery.screen_paths "
                                 "with a train and a valid entry")
            if self.discovery.max_rounds < 1:
                raise ValueError("discovery.max_rounds must be >= 1, got "
                                 f"{self.discovery.max_rounds}")
            if self.discovery.batch_size < 1:
                raise ValueError("discovery.batch_size must be >= 1, got "
                                 f"{self.discovery.batch_size}")
            known = ("caafe", "elfgym", "ferg", "featllm", "promptfe")
            if self.discovery.strategy not in known:
                raise ValueError(f"discovery.strategy must be one of {known}, got "
                                 f"{self.discovery.strategy!r}")
            if self.discovery.metric not in ("adj_gini", "capture_rate"):
                raise ValueError("discovery.metric must be adj_gini|capture_rate, got "
                                 f"{self.discovery.metric!r}")
            if self.discovery.categorical_columns and self.discovery.continuous_columns is not None:
                raise ValueError(
                    "set either discovery.categorical_columns or "
                    "discovery.continuous_columns, not both"
                )
            if not self.discovery.task_description.strip():
                raise ValueError("discovery.task_description is required when discovery is "
                                 "enabled: the proposer needs to know what the data is about.")
            if not self.discovery.few_shot_path:
                raise ValueError("discovery.few_shot_path is required when discovery is "
                                 "enabled: the example rows are precomputed by the "
                                 "dataset's prepare step.")
        indicators = self.data.missing_indicators
        if indicators.scope not in ("candidates", "all"):
            raise ValueError("data.missing_indicators.scope must be candidates|all, "
                             f"got {indicators.scope!r}")
        if indicators.treat_as not in ("new", "source"):
            raise ValueError("data.missing_indicators.treat_as must be new|source, "
                             f"got {indicators.treat_as!r}")
        if not 0.0 <= indicators.min_missing_rate < 1.0:
            raise ValueError("data.missing_indicators.min_missing_rate must be in [0, 1), "
                             f"got {indicators.min_missing_rate}")
        if not indicators.suffix:
            raise ValueError("data.missing_indicators.suffix must not be empty")
        if self.data_quality.distribution_reference not in ("train", "valid", "test"):
            raise ValueError("data_quality.distribution_reference must be train|valid|test, "
                             f"got {self.data_quality.distribution_reference!r}")
        if self.data_quality.distribution_bins < 2:
            raise ValueError("data_quality.distribution_bins must be >= 2, "
                             f"got {self.data_quality.distribution_bins}")
        if self.run.gates not in ("open", "enforce"):
            raise ValueError(f"run.gates must be open|enforce, got {self.run.gates!r}")
        if self.model.task not in ("regression", "binary"):
            raise ValueError(f"model.task must be regression|binary, got {self.model.task!r}")
        tuning = self.model.tuning
        if tuning.mode not in ("shared", "per_variant"):
            raise ValueError(f"model.tuning.mode must be shared|per_variant, got {tuning.mode!r}")
        from validation import plugins

        plugins.load(self.plugins, PROJECT_ROOT)
        plugins.family(self.model.family)                  # registered, or says which are
        unknown = sorted(set(self.analysis.metrics or []) - set(plugins.METRICS))
        if unknown:
            raise ValueError(f"analysis.metrics names unregistered metric(s) {unknown}; "
                             f"registered: {sorted(plugins.METRICS)}")
        if tuning.metric not in plugins.METRICS:
            raise ValueError(f"model.tuning.metric must be a registered metric "
                             f"{sorted(plugins.METRICS)}, got {tuning.metric!r}")
        if tuning.enabled and tuning.n_trials < 1:
            raise ValueError(f"model.tuning.n_trials must be >= 1, got {tuning.n_trials}")
        if tuning.enabled and tuning.mode == "shared" and tuning.tune_on not in self.model.variants:
            raise ValueError(
                f"model.tuning.tune_on={tuning.tune_on!r} is not among model.variants "
                f"{self.model.variants}; with leave_one_in/leave_one_out name a concrete "
                "variant such as 'base_plus_new'")
        if not 0 < self.verdict.max_shap_rank_pct <= 1:
            raise ValueError("verdict.max_shap_rank_pct must be in (0, 1], got "
                             f"{self.verdict.max_shap_rank_pct}")
        if self.feature_selection.ranking not in ("spearman", "mi", "mrmr"):
            raise ValueError("feature_selection.ranking must be spearman|mi|mrmr, "
                             f"got {self.feature_selection.ranking!r}")
        if self.feature_selection.mutual_info.redundancy_stat not in ("max", "mean"):
            raise ValueError("feature_selection.mutual_info.redundancy_stat must be max|mean, "
                             f"got {self.feature_selection.mutual_info.redundancy_stat!r}")
        if self.data.paths:
            unknown = sorted(set(self.data.paths) - {"train", "valid", "test"})
            if unknown:
                raise ValueError(f"data.paths keys must be train/valid/test, got extra: {unknown}")
            if "train" not in self.data.paths:
                raise ValueError("data.paths must include a 'train' entry")
        for key in ("engine", "linkage_engine"):
            if getattr(self.agent, key) not in ("pandas", "spark"):
                raise ValueError(f"agent.{key} must be pandas|spark, got {getattr(self.agent, key)!r}")
        if self.agent.max_complexity not in (None, "simple", "moderate", "complex"):
            raise ValueError("agent.max_complexity must be simple, moderate or complex, got "
                             f"{self.agent.max_complexity!r}")
        if self.verdict.metrics is not None:
            known = {*plugins.metrics_for(self.model.task, self.model.family), "capture"}
            unknown = sorted(set(self.verdict.metrics) - known)
            if unknown or not self.verdict.metrics:
                raise ValueError(f"verdict.metrics names {unknown or 'nothing'}; choose from "
                                 f"{sorted(known)}")
        if self.agent.screen_metrics is not None:
            known = {*plugins.metrics_for(self.model.task, self.model.family), "capture"}
            unknown = sorted(set(self.agent.screen_metrics) - known)
            if unknown or not self.agent.screen_metrics:
                raise ValueError(f"agent.screen_metrics names {unknown or 'nothing'}; choose from "
                                 f"{sorted(known)}")
        w = self.agent.level_weights
        if len(w) != 3 or any(x <= 0 for x in w) or not (w[0] > w[1] > w[2]):
            raise ValueError("agent.level_weights must be three positive numbers, decreasing "
                             f"(p1 > p2 > p3), got {w}")
        if self.agent.ideas_per_round < 3:
            raise ValueError(f"agent.ideas_per_round must be >= 3, got {self.agent.ideas_per_round}")
        if self.agent.max_intents < 1:
            raise ValueError(f"agent.max_intents must be >= 1, got {self.agent.max_intents}")
        known_variants = {"base", "base_plus_new", "new_only", "leave_one_in", "leave_one_out"}
        bad = set(self.model.variants) - known_variants
        if bad:
            raise ValueError(f"unknown model.variants: {sorted(bad)}; allowed {sorted(known_variants)}")


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """Read a YAML config, apply dotted-key overrides, and validate it."""
    with open(path, "r") as fh:
        payload = yaml.safe_load(fh) or {}
    for dotted, value in (overrides or {}).items():
        _set_dotted(payload, dotted, value)
    cfg = Config.from_dict(payload)
    cfg.validate()
    return cfg


def _set_dotted(payload: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = payload
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value
