# src

Four packages. Two produce candidate features, one judges them, one prepares data.

```
preprocessing/   prepare a dataset once: splits, clustering shots       (used by data/*/prepare.ipynb)
validation/      judge features: data quality → selection → models →   (the pipeline; `autofe` CLI)
                 analysis → verdict, on train / valid / test
discovery/       the earlier way to find features - a fixed loop: one   (a stage of the pipeline,
                 prompt per round, the LLM writes code, the screen       when discovery.enabled)
                 scores it. Five strategies (CAAFE, FeatLLM, ...)
agent/           the Model Agent - an LLM that picks tools step by step (its own server, CLI and UI)
```

How they depend on each other - nothing points back up the list:

```
agent ──uses──▶ discovery.screen   (the screen: score a column against base, with its guards)
  │                                  the same yardstick as discovery, so gains compare
  ├──uses──▶ validation             (config, data reading, metrics; the pipeline for Evaluate)
  └──uses──▶ preprocessing.shots    (to generate clustering shots)
discovery ──uses──▶ validation      (data, metrics, the booster)
validation ──runs──▶ discovery      (only as an optional stage, when discovery.enabled)
```

## agent/

```
agent.py         builds the agent and runs its conversation (stages, streaming)
composer/        puts the prompt together: brief and message templates, filled-in sections  ← start here
skills/          the skills, appended to every brief in full
tools/           what the agent can do; each tool checks, runs and records
session.py       one run's state, parameters, events and approvals
workspace.py     what the agent can see: screen rows, sources, the CAS scope
memory.py        earlier runs' features and requests; refuses repeats
execution.py     runs agent-written code in a child process (_child.py), guarded
evaluate.py      an evaluation: verified features through the validation pipeline
llm/             the model: openai, or safechain (client copied from AgenticSys_v2)
server.py, cli.py, setup.py, events.py, synthetic.py   - the app around it
```

The prompt is put together by `agent/composer/`; print one with
`PYTHONPATH=src python -m agent.composer -c configs/synthetic_agent.yaml`.
The earlier loop's prompt is `discovery/prompt.py`.

## validation/

You do not edit this package to change use case - see "Switching use case" below.
What each file is, in the order an evaluation goes through them:

```
config.py        every setting, typed, with its default and why  ← what a config key means
pipeline.py      runs the stages below in order and writes their files
data.py          stage 0 - read train / valid / test into a Dataset
stages/
  data_quality.py      1 - is the new column usable (missing, constant, drift)
  feature_selection.py 2 - does it carry signal the base columns do not
  modeling.py          3 - fit base, base + new, base + each one (its model family)
  base_cache.py            the base model, fitted once and reused
  analysis.py          4 - the metrics per split, each with its gain over base
  verdict.py           5 - which features pass (Gini gain, SHAP rank)
families.py      the model families: xgboost, ugboost                 ┐ what a use case
metrics.py       the built-in metrics: Gini, accuracy (+ deviation),   │ picks by name in
                 capture, RMSE, MAE, R²; ugboost's aida ones           │ its config
statistics.py    the group statistics of Comparison                    │
plugins.py       the registry they all register in; loads a use case's ┘ own file
model.py         fit one model and predict (both the screen and the pipeline use it)
cli.py, preflight.py, status.py, parallel.py, logging_utils.py - the command line around it
```

## Switching use case

A use case is one file: `configs/<use_case>.yaml` (start the server with
`-c configs/<use_case>.yaml`). The Setup page edits the same settings and saves
them beside it. The table of which key does what - model, data, the metrics the
screen and the Metrics page focus on - is at the top of `docs/usecase_setup.md`.

Code is needed only for something new: a metric, statistic or model family that
is not built in goes in the use case's own plugins file (`plugins:` in the config).

## Folders outside src/

```
outputs/         everything a run writes: agent runs (outputs/agent), evaluations,
                 the wiki demo (outputs/wiki_demo) - git-ignored, safe to clear
wiki/            THE wiki the agent reads and its keeper writes - its own git
                 repository, git-ignored here (it may hold private case material)
src/agent/wiki_seed/   the first pages a new wiki/ starts from (committed)
outputs/wiki_demo/wiki a made-up wiki the demo builds - never the real one
```
