"""What a use case adds: model families, metrics and group statistics - by name.

Three registries, filled by decorators. The built-ins register themselves
(validation.families, validation.metrics); a use case adds its own in a file of
its own, named in its config::

    plugins: [usecases/<use_case>/metrics.py]

    # usecases/<use_case>/metrics.py
    from validation.plugins import metric, statistic

    @metric("lib_gini", label="Gini (lib)", higher_is_better=True)
    def lib_gini(df, true_col, pred_col):
        from your_metrics_lib.regression import gini
        return gini(data=df, label=true_col, score=pred_col, n_bins=10)["gini"]

    @statistic("p90_diff", label="P90 difference", format="signed")
    def p90_diff(pos, neg):
        return pos.quantile(.9) - neg.quantile(.9)

``load(paths)`` imports the files (once each); ``describe()`` is what the
frontend reads (``/api/plugins``) to build its columns and charts - so a new
metric shows up there without frontend code.

    metric      fn(df, true_col, pred_col) -> float     one model, one split
    statistic   fn(pos: Series, neg: Series) -> float   a feature, positive vs negative group
    family      a ModelFamily class (validation.families)
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = ["Entry", "FAMILIES", "METRICS", "STATISTICS", "default_metrics", "describe", "screen_metrics", "verdict_metrics", "family", "family_for", "improvement", "load", "metric", "metrics_for", "model_params",
           "model_family", "statistic"]


@dataclass
class Entry:
    """One registered thing: its function or class, and what the frontend shows of it."""
    name: str
    fn: Any
    label: str
    help: str = ""
    format: str = "number"            # number | signed | pct | signed_pct
    higher_is_better: bool = True
    source: str = "built-in"          # the plug-in file it came from
    extra: Dict[str, Any] = field(default_factory=dict)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "label": self.label, "help": self.help, "format": self.format,
                "higher_is_better": self.higher_is_better, "source": self.source, **self.extra}


FAMILIES: Dict[str, Entry] = {}
METRICS: Dict[str, Entry] = {}
STATISTICS: Dict[str, Entry] = {}
_LOADING: List[str] = []              # the plug-in file being imported, for `source`


def _register(table: Dict[str, Entry], name: str, fn: Any, **kw: Any) -> Any:
    source = _LOADING[-1] if _LOADING else "built-in"
    table[name] = Entry(name=name, fn=fn, source=source, **kw)
    return fn


def metric(name: str, *, label: str = "", help: str = "", format: str = "number",
           higher_is_better: bool = True, tasks: Optional[Sequence[str]] = None,
           families: Optional[Sequence[str]] = None) -> Callable[[Callable], Callable]:
    """A model metric: ``fn(df, true_col, pred_col) -> float`` on one split. ``tasks``:
    the model tasks it is for (binary, regression); ``families``: the model families
    (ugboost); None, every one. ``higher_is_better=False`` for an error - its gain is
    then base minus candidate."""
    return lambda fn: _register(METRICS, name, fn, label=label or name, help=help,
                                format=format, higher_is_better=higher_is_better,
                                extra={"tasks": list(tasks) if tasks else None,
                                       "families": list(families) if families else None})


def metrics_for(task: str, family: Optional[str] = None) -> List[str]:
    """The registered metrics for a model task and family, in the order they
    registered. A metric for some families only is left out when no family is given."""
    _builtins()
    return [n for n, e in METRICS.items()
            if (not e.extra.get("tasks") or task in e.extra["tasks"])
            and (not e.extra.get("families") or family in e.extra["families"])]


def default_metrics(cfg: Any) -> Optional[List[str]]:
    """The metrics a config's model family measures and screens on unless the config
    says otherwise (ugboost: aida_ml_metrics'); None when the family has none."""
    _builtins()
    entry = FAMILIES.get(cfg.model.family)
    names = list(getattr(entry.fn, "metrics", None) or []) if entry else []
    known = metrics_for(cfg.model.task, cfg.model.family)
    return [n for n in names if n in known] or None


def improvement(name: str, base: float, candidate: float) -> float:
    """How much better the candidate is on a metric: its gain, or the fall of an error."""
    entry = METRICS.get(name)
    return (candidate - base) if entry is None or entry.higher_is_better else (base - candidate)


def screen_metrics(cfg: Any) -> Optional[Dict[str, float]]:
    """The metrics a feature is screened on by default, each with its least gain:
    ``agent.screen_metrics``, else the model family's (ugboost: aida) at 0; None
    when neither - the screen then gates on Gini and capture by their own settings.
    A run may choose others on Discover."""
    if cfg.agent.screen_metrics is not None:
        return {k: float(v) for k, v in cfg.agent.screen_metrics.items()}
    defaults = default_metrics(cfg)
    return {n: 0.0 for n in defaults} if defaults else None


def verdict_metrics(cfg: Any) -> Dict[str, float]:
    """The metrics an evaluation's verdict judges a feature on, each with its least
    gain: ``verdict.metrics``, else the screen's (Gini's least gain being
    ``verdict.min_gini_gain``, the evaluation's own bar), else Gini alone."""
    if cfg.verdict.metrics is not None:
        return {k: float(v) for k, v in cfg.verdict.metrics.items()}
    chosen = screen_metrics(cfg) or {"adj_gini": 0.0}
    return {n: float(cfg.verdict.min_gini_gain) if n == "adj_gini" else least
            for n, least in chosen.items()}


def statistic(name: str, *, label: str = "", help: str = "", format: str = "signed",
              higher_is_better: bool = True) -> Callable[[Callable], Callable]:
    """A group statistic: ``fn(pos, neg) -> float`` - a feature's values in the
    positive group against the negative one."""
    return lambda fn: _register(STATISTICS, name, fn, label=label or name, help=help,
                                format=format, higher_is_better=higher_is_better)


def model_family(name: str, *, label: str = "", help: str = "") -> Callable[[type], type]:
    """A model family: a class with the methods of validation.families.ModelFamily."""
    def wrap(cls: type) -> type:
        cls.name = name
        return _register(FAMILIES, name, cls, label=label or name, help=help)
    return wrap


def family(name: str) -> Any:
    """A registered family, made - with what is missing said plainly."""
    _builtins()
    if name not in FAMILIES:
        raise ValueError(f"no model family {name!r} - registered: {sorted(FAMILIES)}; "
                         "a use case adds one with @model_family in its plugins file")
    return FAMILIES[name].fn()


def family_for(cfg: Any, paths: Optional[Sequence[str]] = None) -> Any:
    """A config's model family, its plugins loaded first - also in a worker process,
    where a plug-in's family exists only once its file is imported again. ``cfg`` may
    be a family name, with the plug-in files in ``paths``."""
    from validation.config import PROJECT_ROOT

    name = cfg if isinstance(cfg, str) else cfg.model.family
    load(paths if isinstance(cfg, str) else cfg.plugins, PROJECT_ROOT)
    return family(name)


def model_params(cfg: Any) -> Dict[str, Any]:
    """The parameters every fit of a config uses - the screen's and the evaluation's
    alike: its family's defaults for the task (the objective among them), under the
    config's own ``model.params``, and the run's seed unless the params give one."""
    params = family_for(cfg).defaults(cfg.model.task)
    params.update(cfg.model.params or {})
    params.setdefault("seed", cfg.run.seed)
    return params


_loaded: Dict[str, str] = {}


def load(paths: Optional[Sequence[str]], base: Optional[Path] = None) -> List[str]:
    """Import a use case's plug-in files, each once (again if it changed); a relative
    path is from ``base`` (the project root). Returns the files loaded."""
    _builtins()
    out = []
    for raw in paths or []:
        path = Path(raw)
        if not path.is_absolute():
            path = (base or Path.cwd()) / path
        if not path.exists():
            raise FileNotFoundError(f"plugins file {raw} not found (looked at {path})")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if _loaded.get(str(path)) == digest:
            out.append(str(path))
            continue
        module = f"autofe_plugins_{hashlib.sha256(str(path).encode()).hexdigest()[:10]}"
        spec = importlib.util.spec_from_file_location(module, path)
        mod = importlib.util.module_from_spec(spec)
        _LOADING.append(raw)
        try:
            sys.modules[module] = mod
            spec.loader.exec_module(mod)
        finally:
            _LOADING.pop()
        _loaded[str(path)] = digest
        out.append(str(path))
    return out


def _builtins() -> None:
    """The built-in families, metrics and statistics register on import."""
    import validation.families  # noqa: F401
    import validation.metrics  # noqa: F401
    import validation.statistics  # noqa: F401


def describe() -> Dict[str, Any]:
    """The registries as the frontend reads them."""
    _builtins()
    return {"families": [e.describe() for e in FAMILIES.values()],
            "metrics": [e.describe() for e in METRICS.values()],
            "statistics": [e.describe() for e in STATISTICS.values()]}
