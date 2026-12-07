# Feature difficulty: three readings

How hard is a feature? The levels don't say. L1, L2 and L3 record **which data** a
feature reads (`agent.session.FEATURE_LEVELS`, `skills/feature.md`). That is a
data-access label, not a difficulty: a 90-day spend count is L2 and trivial, while a
three-column L1 interaction behind a threshold can be hard to find and hard for the
model to learn. Keep the levels as they are, and record difficulty beside them.

"Difficulty" means three different things. Each one has its own measure, and they
should not be added into one score:

| Reading | Question | Needs | Status |
|---|---|---|---|
| **1. Construction complexity** | How complicated is the script? | the code only | **recorded on every feature** (`agent.complexity`) |
| **2. Learnability gap** | Could the base model have built it from its own columns? | the screen rows | proposed (next to C1) |
| **3. Discovery difficulty** | How often does the agent find it? | many runs | proposed (planted ladder) |

Reading 1 describes the feature, reading 2 says whether it is worth adding, and
reading 3 is the ground truth that tells us whether readings 1 and 2 track anything.

---

## 1. Construction complexity (implemented)

`agent.complexity.construction(code, columns, sources, aggregates, placing)` parses
the build script with `ast` and counts what it does. No data is read and no model is
fitted, so it costs microseconds and every feature gets it, whether or not the
script runs.

`screen_feature` (`agent/tools/screen.py`, `_complexity`) calls it before the script
runs and stores the result on the ledger entry as `entry["complexity"]`. The
`feature_screened` event carries it too, since that event is the entry without its
code. The counts gate nothing by themselves; their **level** can (below).

### Three levels, and the run's cap

The counts group into three levels (`agent.complexity.level`) - the first whose
limits a feature keeps (`LIMITS`, each inclusive):

| Level | depth | operators | inputs | time windows |
|---|---|---|---|---|
| simple | ≤ 1 | ≤ 6 | ≤ 2 | ≤ 1 |
| moderate | ≤ 1 | ≤ 15 | ≤ 4 | ≤ 2 |
| complex | anything more | | | |

The L1 ratio and `PAY_TO_SPEND` (six operators) are simple, and the monthly trend
(depth 2) is complex. The operator limits were loosened from 4 and 10 after real
runs, where the agent's ordinary features had 5-18 operators. Discover offers a cap per run - Simple, Up to moderate,
Any (`RunParams.max_complexity`; the default is `agent.max_complexity`, unset: no
limit). With a cap, the agent's brief states the limits, and `screen_feature`
refuses a feature above them before anything runs, naming the counts that are
over ("operators 8 > 6"); no attempt is spent. The trace shows each screened
feature's level.

### The counts

| Field | What it counts | Literature |
|---|---|---|
| `inputs`, `input_columns` | Distinct data columns the build reads: base columns, source columns and aggregate columns. The id, `as_of`, `period_end` and a source's linkage time column are left out, because they place a row rather than carry a value (the window counts time). | Feature *order*: OpenFE, DIFER |
| `operators`, `by_kind` | Computation nodes in the build script, by kind (below). | PySR's node count |
| `aggregate_operators` | The same count over the code of the aggregates the build reads, kept apart because an aggregate makes several columns and the feature may use only one. | |
| `depth` | Aggregations stacked between raw events and the feature (below). | Deep Feature Synthesis depth |
| `tables` | Sources plus aggregates the build reads. | DFS relationships |
| `time_windows` | Distinct time cuts (below). | |
| `lines` | Lines of build code, with blanks and comments left out. A crude proxy, kept for comparison. | |

**Operator kinds.** The columns are read from the data, not guessed: base columns
from the workspace, source columns from each source's file
(`Workspace.source_columns`), and aggregate columns from each aggregate's output
schema.

| Kind | Counted |
|---|---|
| arithmetic | `+ - * / // % **`, unary minus; `add`, `div`, `abs`, `round` … |
| logic | comparisons (each operator in a chain), `and/or`, `& \| ^ ~`; `isna`, `notna`, `eq`, `gt` … |
| conditional | `where`, `mask`, `np.select`, `F.when`/`otherwise`, `clip`, `between`, `isin`, `cut`, `qcut` … |
| aggregation | `sum`, `mean`, `count`, `size`, `nunique`, `max`, `std`, `quantile`, `head`/`tail`/`nth`, Spark `countDistinct`, `collect_set` …; and the function names inside a named `.agg(x=("col", "sum"))` |
| transform | `log`, `log1p`, `exp`, `sqrt`, `rank`, `diff`, `shift`, `pct_change`, `rolling`, `ewm`, `cumsum`, `lag`, `datediff` … |

Plumbing is not counted: `merge`, `join`, `groupby`, `set_index`, `reset_index`,
`rename`, `copy`, `assign`, `sort_values`, `fillna`. These move data around but don't
compute the feature. A feature padded with bookkeeping should not read as harder.

**Depth** follows Deep Feature Synthesis: each stacked aggregation adds one.

| Shape | Depth |
|---|---|
| row-wise on base columns (a ratio, a threshold) | 0 |
| a group statistic on base columns, or a summary of a source's events in the build | 1 |
| reads a by-transaction aggregate (one row per id already) | 1 |
| reads a by-day/week/month aggregate and groups it again | 2 |

**Time windows** are the distinct day counts from `Timedelta(days=N)`,
`timedelta(days=N)`, `DateOffset`, `F.date_sub`/`date_add(col, N)`, `rolling(N)` and
an aggregate's `window_days`. A number compared with a name computed from `as_of`
also counts: in `age = (m["as_of"] - m["month"]).dt.days`, the comparisons
`age < 92` and `age < 365` are two windows.

### Worked examples (computed, not hand-counted)

An L1 ratio:

```python
out["f"] = base["revolving_bal"] / base["credit_limit"]
```
`inputs 2 · operators 1 (arithmetic 1) · depth 0 · tables 0 · time_windows 0 · lines 4`

The planted pay-to-spend feature (`tests/test_agent_session.py`, `PAY_TO_SPEND`):
90-day payments over 90-day spend, through two linked sources.

`inputs 1 (amount) · operators 6 (arithmetic 2, logic 2, conditional 1, aggregation 1) ·
depth 1 · tables 2 · time_windows 1 · lines 10`

The skill's recent-to-earlier spend trend on a monthly aggregate has `depth 2` and
`time_windows 2` (92 and 365 days). See `tests/test_feature_complexity.py`.

### What it does not see

These are static counts with known blind spots. Each one is a choice, written down
so the numbers are read correctly:

- **Names, not tables.** `inputs` counts distinct column names, so `amount` read from
  both payments and spends counts once. `tables` carries the second source.
- **Code, not execution.** A helper called twice counts once. In `PAY_TO_SPEND`,
  `window_sum` is applied to both sources and its `sum` counts once. This is
  deliberate: it counts what was written, which is closer to what had to be thought
  of.
- **Listed calls only.** A call outside the lists (a custom lambda, `apply`, which
  the code guard refuses anyway) counts as nothing. Add names to `_CALLS` as they
  appear in real runs.
- **Windows by pattern.** A window computed some other way, such as a month index
  compared with a number, is missed.
- **Aggregate operators over-count** when a feature uses one of several columns an
  aggregate makes. That's why they stay in their own field.
- **No domain knowledge.** "Share of spend repaid" is shallow code and a deep idea.
  The code can't see that, which is why reading 3 exists.

---

## 2. Learnability gap (proposed)

*Could the base model have built this feature from what it already has?*

Tree ensembles synthesise some constructions and not others. Heaton (2016) found
that gradient-boosted machines fail to learn some count and ratio-difference
features themselves. A 2026 preprint finds that XGBoost's column subsampling makes
ratio-like interactions harder still. A feature the model can't approximate is one
it can only get from us.

**Measure.** On the screen rows, fit a small model of the incumbent's class (a
shallow GBDT) to predict the feature from the base columns, and take
`learnability_gap = 1 − R²` on held-out rows. Use rank R² or a rank-transformed
target so a monotone rescaling doesn't count as new.

**Where.** Next to C1 in `agent.checks`. C1 is pairwise Spearman against one model
column, and its docstring notes that a feature rebuilt from two or three columns
passes it. This is the multi-column generalisation. Start it as information only,
like C2. It costs one small fit, so it can run on a subsample of the screen rows.

**Read it with the gain.** A high gap and no Gini gain is noise the model rightly
can't reproduce. A high gap and a gain is the feature worth having.

---

## 3. Discovery difficulty (proposed)

*How often does the agent find it?* This is the empirical definition, and the one
readings 1 and 2 should be checked against.

**A planted ladder.** `agent.synthetic` already plants one signal (90-day pay-back)
and one leak. Extend it to a set of signals of graded construction: a single column,
a ratio, a ratio behind a threshold, a windowed aggregate, a trend across two
windows, an aggregate of an aggregate. Each signal carries its own share of the
outcome, so finding it shows as a verified feature that matches it in values (C0's
rank correlation).

**Solve rate.** Run each direction R times per configuration (seeds, K, model). A
signal's difficulty is the share of runs that find it. Score two stages separately,
because ELF-Gym found LLMs match about 56% of expert features in meaning but only
about 13% in implementation:

- **idea found:** an idea on the board describes the signal;
- **feature built:** a verified feature correlates with the planted column above a
  threshold.

**Ability-adjusted (IRT).** With several models or agent configurations, fit an
item response model, P(found) = σ(ability − difficulty). It separates how hard a
signal is from how strong the solver is, and a planted signal then has one difficulty
however many weak or strong runs were made.

**Calibration.** Regress solve rate on the construction counts and the learnability
gap. That says which counts predict difficulty, and gives grounded weights if a
single score is ever wanted. Until then, no composite score is defined, on purpose.

---

## Sources

- Heaton, [An Empirical Analysis of Feature Engineering for Predictive Modeling](https://arxiv.org/abs/1701.07852) (2016): which constructions each model class learns by itself.
- [Intra-tree Column Subsampling Hinders XGBoost Learning of Ratio-like Interactions](https://arxiv.org/abs/2601.08121) (2026 preprint).
- [OpenFE](https://arxiv.org/abs/2211.12507) and its [FAQ](https://openfe-document.readthedocs.io/en/latest/FAQ.html); [DIFER](https://arxiv.org/abs/2010.08784): feature order.
- [Featuretools: Deep Feature Synthesis](https://featuretools.alteryx.com/en/latest/getting_started/afe.html): depth as stacked primitives.
- [PySR / SymbolicRegression.jl](https://arxiv.org/abs/2305.01582): expression complexity as a node count, weighted per operator.
- [ELF-Gym](https://arxiv.org/abs/2410.12865): semantic vs implementation match to expert features.
- [FeatEng](https://arxiv.org/abs/2410.23331): a taxonomy of LLM-written features, including strong domain knowledge.
- [Lost in Benchmarks? (PSN-IRT)](https://arxiv.org/abs/2505.15055) and [agentic IRT](https://arxiv.org/abs/2604.00594): item difficulty separated from solver ability.
