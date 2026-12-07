"""The setup step: where the model database, the context and the extra data live.

The run config (YAML) gives the defaults. What the user changes on the Setup
page is kept as dotted-key overrides in ``<agent.run_dir>/workspace_overrides.json``
and applied on top of the YAML - so the YAML stays the reviewed default, a
restart keeps the user's choices, and "reset" is deleting one file.

The page is in blocks - the task, the model materials (dataset, shots,
context), the additional materials (folder, datasets, scope), evaluation, the
target cases inference scores - each applied on its own. A change is applied only if the workspace it
describes actually loads: the screen files are read, every other file must
exist (the splits are not read - they may be tens of GB).

Small files - the task context, column descriptions, scope notes - can be
uploaded instead of pointed at; they are kept under ``<agent.run_dir>/uploads``
and the setting points there. A Word or PDF note is stored with its text
extracted, since the agent reads text.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import yaml

from agent.tools.shots import parse_spec
from agent.workspace import Workspace
from validation.config import AdditionalDataConfig, Config

__all__ = ["BLOCKS", "Setup", "UPLOAD_LIMIT", "blocks", "fields"]

UPLOAD_LIMIT = 10 * 1024 * 1024
UPLOAD_KINDS = {
    "context": (".md", ".txt", ".json", ".csv"),
    "source_schema": (".json",),
    "scope_file": (".csv",),
    "scope_note": (".md", ".txt", ".docx", ".pdf"),
    "shot_spec": (".md",),
    "shot_table": (".csv",),
}

_CASES = "discovery.additional_data.target_cases"
_WH = "agent.warehouse"

# kind: path - a big file, pointed at; file - a small file, path or upload;
# files - a list of small files; text / longtext - a value; texts - a list of values;
# yaml - a mapping, edited as YAML; checks - some of a list of options.
BLOCKS: list[dict[str, Any]] = [
    {"key": "task", "title": "Task description", "folder": False, "help": "",
     "fields": {
         "discovery.task_description": {"label": "Task description", "kind": "longtext",
                                        "help": "What the features should improve"},
     }},
    {"key": "model_folder", "title": "Folder", "folder": True,
     "help": "The model materials' files below are names inside this folder; a name starting "
             "with / points elsewhere. It is where they lie, not a setting of its own.",
     "fields": {}},
    {"key": "model", "title": "Model dataset", "folder": True, "help": "",
     "fields": {
         "data.paths.train": {"label": "Train", "kind": "path",
                              "help": "Rows the final models fit on"},
         "data.paths.valid": {"label": "Valid", "kind": "path",
                              "help": "Rows for early stopping in the final models"},
         "data.paths.test": {"label": "Test (out of time)", "kind": "path",
                             "help": "The hold-out evaluation scores on; the agent never sees it"},
         "discovery.screen_paths.train": {"label": "Screen fit", "kind": "path",
                                          "help": "Sample the screen fits each feature on"},
         "discovery.screen_paths.valid": {"label": "Screen score", "kind": "path",
                                          "help": "Sample the screen scores each feature on"},
         "data.target": {"label": "Target column", "kind": "text",
                         "help": "What the model predicts"},
         "data.id_cols": {"label": "Id column", "kind": "text",
                          "help": "One row key, used to join features back"},
         "data.id_format": {"label": "Id format", "kind": "text",
                             "help": "How the id encodes the join keys and the as-of date"},
     }},
    {"key": "shots", "title": "Shots", "folder": False,
     "help": "Example rows that show the agent what the data values look like, to inform "
             "feature generation - the clustering shots first, then your own categories "
             "for additional information, such as contrastive examples.",
     "fields": {
         "discovery.few_shot_path": {"label": "Clustering shots", "kind": "file",
                                     "upload": "context",
                                     "help": "Rows picked per class by KMeans, with a batch "
                                             "column (.csv)"},
         "discovery.shot_spec_paths": {"label": "Your shot categories", "kind": "files",
                                   "upload": "shot_spec",
                                   "help": "One markdown spec per category, appended in order"},
     }},
    {"key": "context", "title": "Context", "folder": False, "help": "",
     "fields": {
         "discovery.task_context_path": {"label": "Model and data description", "kind": "file",
                                         "upload": "context",
                                         "help": "Background on the model, its use and its data (.md)"},
         "discovery.column_descriptions_path": {"label": "Column descriptions", "kind": "file",
                                                "upload": "context",
                                                "help": "JSON of {column: meaning}"},
     }},
    {"key": "folder", "title": "Folder", "folder": True,
     "help": "Paths below - sources and scope files - may be given relative to this folder.",
     "fields": {
         "discovery.additional_data.dir": {"label": "Additional materials folder", "kind": "path",
                                       "help": "Holds the sources and, by default, the scopes' variable lists"},
     }},
    {"key": "additional", "title": "Additional datasets", "folder": False,
     "help": "Sources: data + sample JSON in the folder, or registered by path.",
     "fields": {}},
    {"key": "scope", "title": "Scope", "folder": False,
     "help": "Beyond the model dataset and additional data, the agent writes data pull "
             "queries for tables within these scopes - CAS, say - or proposes a data request "
             "beyond them. Each scope's variables are flagged by whether the model uses them, "
             "with your notes on how to use them.",
     "fields": {}},                      # one section per configured scope: _scope_fields
    {"key": "evaluation", "title": "Evaluation pipeline", "folder": False, "help": "",
     "fields": {
         "model.family": {"label": "Model family", "kind": "select", "options": [],
                          "section": "Model",
                          "help": "Fits both the screen and the evaluation - xgboost, ugboost, or "
                                  "one a plugins file registers"},
         "model.task": {"label": "Task", "kind": "select", "options": ["binary", "regression"],
                        "section": "Model", "help": "What the target is: a 0/1 outcome or an amount"},
         "data.treatment": {"label": "Treatment column", "kind": "text", "null_if_empty": True,
                            "section": "Model", "help": "ugboost: the treatment, kept beside the features and never one "
                                    "of them; empty for none"},
         "model.num_boost_round": {"label": "Boosting rounds", "kind": "number", "int": True,
                                   "section": "Model",
                                   "help": "Upper bound; early stopping ends sooner (ugboost: num_trees)"},
         "model.early_stopping_rounds": {"label": "Early stopping", "kind": "number", "int": True,
                                         "section": "Model", "help": "Rounds without a valid gain"},
         "model.params": {"label": "Model parameters", "kind": "yaml", "section": "Model",
                          "help": "The family's own parameters, as YAML - xgboost: eta, max_depth ...; "
                                  "ugboost: target_treatment, algorithm, constraints, predict ..."},
         "model.tuning.enabled": {"label": "Tune hyper-parameters", "kind": "bool",
                                  "section": "Model", "help": "Optuna search before training - slower"},
         "model.tuning.metric": {"label": "Tune on", "kind": "select", "options": [],
                                 "section": "Model", "help": "Any registered metric"},
         "plugins": {"label": "Plugins files", "kind": "files", "section": "Metrics",
                     "help": "Python files of the use case's own metrics, statistics and model "
                             "families (@metric, @statistic, @model_family) - from the project root"},
         "analysis.metrics": {"label": "Metrics measured", "kind": "checks", "options": [],
                              "section": "Metrics", "fixed": ["Gini", "Accuracy", "Capture rate"],
                              "help": "Beside Gini, accuracy and capture rate, which are always "
                                      "measured - each with its gain over base. A plugins file's "
                                      "metrics appear once it is applied"},
         "analysis.capture_rate_percents": {"label": "Capture rate at", "kind": "numbers",
                                            "section": "Report",
                                            "help": "Top shares of scores, e.g. 0.10, 0.05, 0.01"},
         "analysis.shap.enabled": {"label": "SHAP ranks", "kind": "bool", "section": "Report",
                                   "help": "Where each new feature ranks in its model"},
         "analysis.shap.sample_size": {"label": "SHAP sample rows", "kind": "number", "int": True,
                                       "section": "Report", "help": "Test rows SHAP is computed on"},
         "verdict.min_gini_gain": {"label": "Min Gini gain", "kind": "number", "section": "Verdict",
                                   "help": "On test, against base, for a PASS"},
         "verdict.metrics": {"label": "Verdict metrics", "kind": "yaml", "null_if_empty": True,
                             "section": "Verdict",
                             "help": "metric: the least gain on test for a PASS, one per line "
                                     "(e.g. aida_accuracy: 0.0). Empty: the screen's metrics, "
                                     "Gini's least gain being Min Gini gain"},
         "verdict.max_shap_rank_pct": {"label": "Max SHAP rank", "kind": "number",
                                       "section": "Verdict",
                                       "help": "Share of the ranking a feature must land within"},
         "feature_selection.spearman.redundancy_max_abs": {
             "label": "Redundancy limit |rho|", "kind": "number", "section": "Verdict",
             "help": "Above this a feature duplicates a base column"},
         "run.gates": {"label": "Gates", "kind": "select", "options": ["open", "enforce"],
                       "section": "Verdict",
                       "help": "open: measure every feature; enforce: drop failures before modelling"},
     }},
    {"key": "warehouse", "title": "Full data (BigQuery)", "folder": False,
     "help": "Off: an evaluation runs every script here, on the local splits. On: each feature "
             "becomes one BigQuery query, checked against the screen's values, run over the full "
             "splits, exported to the bucket and downloaded - the model still trains here.",
     "fields": {
         f"{_WH}.enabled": {"label": "Evaluate in BigQuery", "kind": "bool", "section": "BigQuery"},
         f"{_WH}.billing_project": {"label": "Billing project", "kind": "text", "section": "BigQuery",
                                    "help": "The project queries are billed to"},
         f"{_WH}.dataset": {"label": "Dataset", "kind": "text", "section": "BigQuery",
                            "help": "project.dataset where feature tables are made"},
         f"{_WH}.id_column": {"label": "Id column", "kind": "text", "null_if_empty": True,
                              "section": "BigQuery", "help": "The id in the split tables"},
         f"{_WH}.max_gb": {"label": "Max GB scanned", "kind": "number", "optional": True,
                           "section": "BigQuery",
                           "help": "A query that would scan more is refused"},
         f"{_WH}.splits": {"label": "Split tables", "kind": "yaml", "section": "Tables",
                           "help": "train / valid / test: project.dataset.table each"},
         f"{_WH}.sources": {"label": "Source tables", "kind": "yaml", "section": "Tables",
                            "help": "Each additional dataset, by the name features use: its table"},
         f"{_WH}.bucket": {"label": "Bucket prefix", "kind": "text", "section": "Export",
                           "help": "gs://bucket/prefix the features are exported to"},
         f"{_WH}.tools_path": {"label": "Tools folder", "kind": "text", "null_if_empty": True,
                               "section": "Export", "help": "Holds bq_to_gcs.py and gcs_data_manager"},
     }},
    {"key": "cases_folder", "title": "Folder", "folder": True,
     "help": "Holds the target cases' rows and their histories; each history defaults to the "
             "source's own file name in it.",
     "fields": {
         "discovery.additional_data.target_cases.dir": {
             "label": "Target cases folder", "kind": "path",
             "help": "Absolute, or from the project root"},
     }},
    {"key": "target_cases", "title": "Target cases", "folder": False,
     "help": "The cases you care about - high-balance defaulters, say - scored at inference by "
             "the base model and by every evaluated model. Their rows are shaped like the model "
             "data (more columns are fine); each additional dataset the features read needs the "
             "cases' own history of it, in the same format.",
     "fields": {
         "discovery.additional_data.target_cases.rows": {
             "label": "Transactions", "kind": "path", "section": "Cases",
             "help": "The cases' transactions (.csv or .parquet)"},
     }},
    # Set on the Preliminary results page, not on Setup.
    {"key": "preliminary", "title": "Preliminary results", "folder": False,
     "help": "How the cases line up and what they are set against.",
     "fields": {
         "discovery.additional_data.target_cases.event_column": {
             "label": "Event date column", "kind": "text", "null_if_empty": True,
             "help": "Preliminary results line the cases up on the days before it; empty: each "
                     "case's last row"},
         "discovery.additional_data.target_cases.compare": {
             "label": "Comparison scores", "kind": "texts",
             "help": "Scores the cases already carry (cdss, tsr ...), drawn beside the features; "
                     "comma separated"},
         "discovery.additional_data.target_cases.negatives": {
             "label": "Non-cases sampled", "kind": "number", "int": True,
             "help": "Non-case customers of the screen sample, the negative group"},
     }},
]
# Keys that moved out of the agent section: overrides saved before still load.
MOVED = {"agent.id_format": "data.id_format",
         "agent.shot_spec_paths": "discovery.shot_spec_paths",
         "agent.additional_data_dir": "discovery.additional_data.dir",
         "agent.linkage_dir": "discovery.additional_data.linkage_dir",
         "agent.scope_glob": "discovery.additional_data.scopes.CAS.glob",
         "agent.scope_paths": "discovery.additional_data.scopes.CAS.paths",
         "agent.scope_notes_paths": "discovery.additional_data.scopes.CAS.notes_paths",
         "discovery.additional_data.scope_glob": "discovery.additional_data.scopes.CAS.glob",
         "discovery.additional_data.scope_paths": "discovery.additional_data.scopes.CAS.paths",
         "discovery.additional_data.scope_notes_paths":
             "discovery.additional_data.scopes.CAS.notes_paths"}


def _scope_fields(names: list[str]) -> dict[str, dict[str, Any]]:
    """The Scope block's fields: the same three for each scope, under its keyword."""
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        key = f"discovery.additional_data.scopes.{name}"
        out[f"{key}.glob"] = {"label": "Files in the folder", "kind": "text", "section": name,
                              "help": "Pattern of its variable lists in the additional data folder"}
        out[f"{key}.paths"] = {"label": "More variable lists", "kind": "files",
                               "upload": "scope_file", "section": name,
                               "help": "Flagged exports kept elsewhere (.csv)"}
        out[f"{key}.notes_paths"] = {"label": "Notes", "kind": "files", "upload": "scope_note",
                                     "section": name,
                                     "help": "Your guidance on this scope, for the agent "
                                             "(.md, .txt, .docx, .pdf)"}
    return out


def source_files(cfg: Config) -> dict[str, str | None]:
    """The additional datasets, as the Additional datasets block lists them - each
    sample JSON in the folder, and each registered one - with the name of its data
    file (None for schema only). Read from the folder, not the data."""
    extra = cfg.discovery.additional_data
    folder = Path(extra.dir) if extra.dir else None
    out: dict[str, str | None] = {}
    if folder and folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            if path.name == "sources.json":
                for name, entry in json.loads(path.read_text() or "{}").items():
                    out[name] = Path(entry["data"]).name if entry.get("data") else None
                continue
            name = path.name
            for suffix in ("_data_sample.json", ".json"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            data = next((folder / f"{name}{s}" for s in (".parquet", ".csv")
                         if (folder / f"{name}{s}").exists()), None)
            out.setdefault(name, data.name if data else None)
    return dict(sorted(out.items()))


def _case_fields(cfg: Config, fields: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The Target cases block: the cases' settings, then a history per additional
    dataset - by default the dataset's own file name, in the cases' folder."""
    histories = {f"{_CASES}.sources.{name}": {
        "label": name, "kind": "path", "section": "Histories", "source_file": data,
        "help": f"The cases' own {name}, in the same format as {data or 'the source'}"}
        for name, data in source_files(cfg).items()}
    return {**fields, **histories}


def _registered(cfg: Config) -> dict[str, list[str]]:
    """The choices the plugins give: model families, and metrics - every one to tune
    on, those beside Gini and capture to measure."""
    from validation import plugins
    from validation.config import PROJECT_ROOT
    from validation.stages.analysis import BUILT_IN

    try:
        plugins.load(cfg.plugins, PROJECT_ROOT)
    except Exception:  # noqa: BLE001 - a broken plugins file is refused when applied
        plugins.load([], PROJECT_ROOT)
    return {"model.family": list(plugins.FAMILIES),
            "model.tuning.metric": list(plugins.METRICS),
            "analysis.metrics": [n for n in plugins.METRICS if n not in BUILT_IN]}


def _metric_info() -> dict[str, dict[str, Any]]:
    """What the page shows of each metric choice: its label, what it measures, the
    tasks it is for, which way is better and the file it came from."""
    from validation import plugins

    return {n: {"label": e.label, "help": e.help, "tasks": e.extra.get("tasks"),
                "families": e.extra.get("families"),
                "higher_is_better": e.higher_is_better, "source": e.source}
            for n, e in plugins.METRICS.items()}


def _eval_fields(cfg: Config, fields: dict[str, Any]) -> dict[str, dict[str, Any]]:
    options = _registered(cfg)
    info = _metric_info()
    out = {}
    for k, meta in fields.items():
        if k in options:
            meta = {**meta, "options": options[k]}
            if k != "model.family":
                meta["option_info"] = {n: info[n] for n in options[k]}
        out[k] = meta
    return out


def blocks(cfg: Config) -> list[dict[str, Any]]:
    """The Setup page's blocks for this config - the Scope block has its scopes, the
    Target cases block a history per source, the evaluation the registered choices."""
    names = list(cfg.discovery.additional_data.scopes)
    return [{**b, "fields": _scope_fields(names)} if b["key"] == "scope"
            else {**b, "fields": _case_fields(cfg, b["fields"])} if b["key"] == "target_cases"
            else {**b, "fields": _eval_fields(cfg, b["fields"])} if b["key"] == "evaluation"
            else b for b in BLOCKS]


def fields(cfg: Config) -> dict[str, dict[str, Any]]:
    return {k: {**meta, "block": b["key"]} for b in blocks(cfg) for k, meta in b["fields"].items()}


def _lists(fields: dict[str, dict[str, Any]]) -> set[str]:
    return {k for k, meta in fields.items() if meta["kind"] == "files"}


def _files(fields: dict[str, dict[str, Any]]) -> set[str]:
    return {k for k, meta in fields.items() if meta["kind"] in ("path", "file", "files")}


def _coerce(meta: dict[str, Any], value: Any) -> Any:
    """A form value as the config wants it: numbers, flags, lists of numbers."""
    kind = meta["kind"]
    if kind == "number":
        if value in ("", None) and meta.get("optional"):
            return None
        if value in ("", None):
            raise ValueError(f"{meta['label']} needs a number")
        number = float(value)
        return int(number) if meta.get("int") else number
    if kind == "bool":
        return value if isinstance(value, bool) else str(value).lower() in ("true", "1", "yes", "on")
    if kind == "numbers":
        items = value if isinstance(value, list) else re.split(r"[\s,;]+", str(value).strip())
        return [float(v) for v in items if str(v).strip()]
    if kind == "select" and value not in meta["options"]:
        raise ValueError(f"{meta['label']} must be one of {meta['options']}")
    if kind == "texts":
        items = value if isinstance(value, list) else re.split(r"[\s,;]+", str(value or "").strip())
        return [str(v).strip() for v in items if str(v).strip()]
    if kind == "checks":
        items = list(value or [])
        unknown = [v for v in items if v not in meta["options"]]
        if unknown:
            raise ValueError(f"{meta['label']}: not registered - {unknown}")
        return items
    if kind == "yaml":
        try:
            parsed = yaml.safe_load(value) if isinstance(value, str) else value
        except yaml.YAMLError as error:
            raise ValueError(f"{meta['label']} is not valid YAML: {error}") from error
        if parsed is None:
            return None if meta.get("null_if_empty") else {}
        if not isinstance(parsed, dict):
            raise ValueError(f"{meta['label']} must be a mapping (key: value lines)")
        return parsed
    if kind == "text" and value == "" and meta.get("null_if_empty"):
        return None
    return value


def _get(cfg: Config, dotted: str) -> Any:
    node: Any = cfg
    for key in dotted.split("."):
        if node is None:
            return ""
        node = node.get(key) if isinstance(node, dict) else getattr(node, key)
    if dotted == "data.id_cols":
        return node[0] if node else ""
    if dotted.startswith(f"{_CASES}.sources.") and not node:
        node = case_history_default(cfg, dotted.rsplit(".", 1)[1])
    if node and (dotted == f"{_CASES}.rows" or dotted.startswith(f"{_CASES}.sources.")):
        # A bare name inside the cases' folder, shown and checked as the full path.
        folder = cfg.discovery.additional_data.target_cases.dir
        from agent.infer import _resolve
        return str(_resolve(node, folder))
    if isinstance(node, (list, tuple)):
        return list(node)
    return node if node is not None else ""




def case_history_default(cfg: Config, source: str) -> str | None:
    """A source's history for the cases, when none is given: the source's own data
    file name, in the cases' folder."""
    folder = cfg.discovery.additional_data.target_cases.dir
    data = source_files(cfg).get(source)
    return str(Path(folder) / data) if folder and data else None


def _shown(meta: dict[str, Any], value: Any) -> Any:
    """A value as the page edits it: a mapping as YAML text, all the options when
    none is chosen (None: every registered metric)."""
    if meta["kind"] == "yaml":
        return yaml.safe_dump(value, sort_keys=False, default_flow_style=False).strip() if value else ""
    if meta["kind"] == "checks" and value in ("", None):
        return list(meta["options"])
    if meta["kind"] == "texts" and value in ("", None):
        return []
    return value


def _set(payload: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        payload = payload.setdefault(key, {})
    payload[keys[-1]] = value


def _text_of(path: Path) -> str:
    """Plain text from a note: as is, or pulled out of a .docx / .pdf."""
    if path.suffix == ".docx":
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf8", errors="replace")
        paragraphs = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
        return "\n".join("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p)) for p in paragraphs)
    if path.suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ValueError("reading a PDF needs pypdf (pip install pypdf); "
                             "or upload the note as .md or .txt") from error
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(errors="replace")


class Setup:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.base = self._config({})
        self.root = Path(self.base.agent.run_dir)
        self.path = self.root / "workspace_overrides.json"
        self.error: str | None = None

    def overrides(self) -> dict[str, Any]:
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        return {MOVED.get(k, k): v for k, v in saved.items()}

    def load(self) -> tuple[Config, Workspace]:
        """The workspace with the saved overrides - or the YAML's, if they no
        longer load (a file moved), with the reason kept for the Setup page."""
        overrides = self.overrides()
        if overrides:
            try:
                cfg = self._config(overrides)
                return cfg, Workspace.from_config(cfg)
            except Exception as error:  # noqa: BLE001 - reported, then fall back
                self.error = f"saved setup no longer loads ({error}); using the config file"
        return self.base, Workspace.from_config(self.base)

    def _config(self, overrides: dict[str, Any]) -> Config:
        payload = yaml.safe_load(open(self.config_path)) or {}
        if any(k.startswith("discovery.additional_data.scopes.") for k in overrides):
            # A scope edited on the page, in a config that names none: start from
            # the default one, so the edit adds to it rather than replacing it.
            extra = payload.setdefault("discovery", {}).setdefault("additional_data", {})
            if "scopes" not in extra:
                extra["scopes"] = {name: dataclasses.asdict(scope) for name, scope
                                   in AdditionalDataConfig().scopes.items()}
        for dotted, value in overrides.items():
            _set(payload, dotted, [value] if dotted == "data.id_cols" else value)
        cfg = Config.from_dict(payload)
        cfg.validate()
        return cfg

    def view(self, cfg: Config) -> dict[str, Any]:
        overrides = self.overrides()
        return {
            "config_file": self.config_path,
            "blocks": [{"key": b["key"], "title": b["title"], "help": b["help"],
                        "folder": b["folder"],
                        "fields": [{"key": k, **{m: v for m, v in meta.items()},
                                    "value": _shown(meta, _get(cfg, k)),
                                    "default": _shown(meta, _get(self.base, k)),
                                    "changed": k in overrides}
                                   for k, meta in b["fields"].items()]}
                       for b in blocks(cfg)],
            "upload_limit": UPLOAD_LIMIT,
            "error": self.error,
        }

    def apply(self, values: dict[str, Any]) -> tuple[Config, Workspace]:
        """Validate the new settings by loading them; save them only if they load."""
        try:
            known = fields(self._config(self.overrides()))
        except Exception:  # noqa: BLE001 - saved overrides that no longer load
            known = fields(self.base)
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"not setup fields: {unknown}")
        for key in _lists(known) & set(values):
            if not isinstance(values[key], list):
                raise ValueError(f"{key} takes a list of paths")
        values = {k: _coerce(known[k], v) for k, v in values.items()}
        merged = {**self.overrides(), **values}
        for whole in [k for k in values if known[k]["kind"] == "yaml"]:
            # The mapping is edited whole: older overrides of its keys go with it.
            merged = {k: v for k, v in merged.items() if not k.startswith(whole + ".")}
        overrides = {k: v for k, v in merged.items() if v != _get(self.base, k)}
        cfg = self._config(overrides)
        missing = []
        for key in _files(known) & set(values):
            for path in (_get(cfg, key) if key in _lists(known) else [_get(cfg, key)]):
                if path and not Path(str(path)).exists():
                    missing.append(f"{known[key]['label']}: {path}")
        if missing:
            raise ValueError("not found - " + "; ".join(missing))
        for path in cfg.discovery.shot_spec_paths:
            parse_spec(Path(path).read_text(errors="replace"), Path(path).stem)
        ws = Workspace.from_config(cfg)
        if cfg.data.target not in ws.screen.columns:
            raise ValueError(f"target {cfg.data.target!r} is not in the screen files")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(overrides, indent=2))
        self.error = None
        return cfg, ws

    def reset(self) -> tuple[Config, Workspace]:
        self.path.unlink(missing_ok=True)
        self.error = None
        return self.base, Workspace.from_config(self.base)

    # -------------------------------------------------------------- files
    def save_upload(self, kind: str, filename: str, content: bytes) -> dict[str, Any]:
        """Keep an uploaded small file; return the path a setting can point at."""
        if kind not in UPLOAD_KINDS:
            raise ValueError(f"unknown upload kind {kind!r}")
        name = Path(filename or "").name
        suffix = Path(name).suffix.lower()
        if not name or suffix not in UPLOAD_KINDS[kind]:
            raise ValueError(f"{kind} uploads take {', '.join(UPLOAD_KINDS[kind])}; got {name!r}")
        if len(content) > UPLOAD_LIMIT:
            raise ValueError(f"{name} is {len(content) / 1e6:.1f} MB; uploads are for small files "
                             f"(up to {UPLOAD_LIMIT // 2**20} MB) - point at big files by path")
        folder = self.root / "uploads" / kind
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        target.write_bytes(content)
        if kind == "scope_note" and suffix in (".docx", ".pdf"):
            text = _text_of(target)
            if not text.strip():
                raise ValueError(f"no text could be read from {name}")
            target = target.with_suffix(target.suffix + ".txt")
            target.write_text(text)
        if kind == "source_schema":
            json.loads(target.read_text())          # must parse
        if kind == "shot_spec":
            parse_spec(target.read_text(errors="replace"), target.stem)   # must have ids
        return {"path": str(target), "name": name, "bytes": len(content),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    @staticmethod
    def check(paths: list[str]) -> dict[str, dict[str, Any]]:
        """Whether each path exists, and how big it is - for the form's ticks."""
        out = {}
        for p in paths:
            path = Path(str(p))
            out[str(p)] = {"exists": path.exists(), "dir": path.is_dir(),
                           "bytes": path.stat().st_size if path.is_file() else None}
        return out
