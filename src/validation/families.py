"""Model families: what a use case's model is - XGBoost, ugboost, or one it adds.

The screen and the evaluation fit the *same* family (``model.family`` in the
config), through one interface, so a screen score and a verdict score describe
the same model (validation.model). A family is a class registered by name::

    @model_family("xgboost")
    class XGBoost(ModelFamily): ...

and a use case adds its own the same way in its plugins file (validation.plugins).

    fit(matrices, targets, names, params, ..., columns)   train on "train", predict
                                                           every split given
    predict(model, matrix, names, columns=...)             score new rows
    save(model, stem) / load(path)                         the model file (suffix)
    importance(model, names)                               gain per feature, or None
    contributions(model, matrix, names)                    per-row contributions
                                                           (SHAP-like), or None
    version()                                              for the base cache key

``columns`` carries what a family needs beside the features, split by split - a
treatment column for ugboost (``data.treatment``) - as DataFrames.

ugboost is only installed in the private environment: it is imported inside its
methods, and a missing install says so where it is first needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from validation.model import FitResult
from validation.plugins import model_family

__all__ = ["ModelFamily", "XGBoost", "UGBoost", "model_file"]


def model_file(models: Path, variant: str) -> Optional[Path]:
    """A variant's saved model in a models folder, whatever its family's suffix."""
    found = sorted(p for p in Path(models).glob(f"{variant}.*") if not p.name.endswith(".tmp"))
    return found[0] if found else None


class ModelFamily:
    """The interface; a family overrides what it can do."""
    name = "?"
    suffix = ".bin"
    early_stopping = False             # uses a "valid" split to stop
    metrics: Sequence[str] = ()        # measured and screened on by default, beside Gini

    def defaults(self, task: str) -> Dict[str, Any]:
        """Its parameters when the config gives none."""
        return {}

    def measurable(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        """Its parameters for the screen, where one new column must be able to show."""
        return dict(params)

    def fit(self, matrices: Mapping[str, np.ndarray], targets: Mapping[str, np.ndarray],
            feature_names: Sequence[str], params: Mapping[str, Any], *, num_boost_round: int,
            early_stopping_rounds: Optional[int] = None,
            weights: Optional[Mapping[str, Optional[np.ndarray]]] = None, nthread: int = 1,
            verbose_eval: int = 0,
            columns: Optional[Mapping[str, pd.DataFrame]] = None) -> FitResult:
        raise NotImplementedError

    def predict(self, model: Any, matrix: np.ndarray, feature_names: Sequence[str], *,
                best_iteration: Optional[int] = None,
                columns: Optional[pd.DataFrame] = None) -> np.ndarray:
        raise NotImplementedError

    def save(self, model: Any, stem: Path) -> Path:
        raise NotImplementedError

    def load(self, path: Path, params: Optional[Mapping[str, Any]] = None) -> Any:
        """A saved model; ``params`` are the config's, for a family that keeps what it
        needs to score there rather than in the file."""
        raise NotImplementedError

    def feature_names(self, model: Any) -> Optional[list[str]]:
        return None

    def importance(self, model: Any, feature_names: Sequence[str]) -> Optional[Dict[str, float]]:
        return None

    def contributions(self, model: Any, matrix: np.ndarray, feature_names: Sequence[str], *,
                      best_iteration: Optional[int] = None) -> Optional[np.ndarray]:
        return None

    def version(self) -> str:
        return "?"


@model_family("xgboost", label="XGBoost", help="Gradient-boosted trees (xgboost 1.7)")
class XGBoost(ModelFamily):
    suffix = ".json"
    early_stopping = True

    def defaults(self, task: str) -> Dict[str, Any]:
        common = {"eta": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8,
                  "min_child_weight": 10}
        if task == "binary":
            return {"objective": "binary:logistic", "eval_metric": "auc", **common}
        return {"objective": "reg:squarederror", "eval_metric": "rmse", **common}

    def measurable(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        # Column sampling could hide the one column under test from every tree.
        return {**dict(params), **{k: 1.0 for k in ("colsample_bytree", "colsample_bylevel",
                                                    "colsample_bynode") if k in params}}

    def fit(self, matrices, targets, feature_names, params, *, num_boost_round,
            early_stopping_rounds=None, weights=None, nthread=1, verbose_eval=0, columns=None):
        from validation.model import fit_booster

        return fit_booster(matrices, targets, feature_names, params, num_boost_round=num_boost_round,
                           early_stopping_rounds=early_stopping_rounds, weights=weights,
                           nthread=nthread, verbose_eval=verbose_eval)

    def _matrix(self, matrix, feature_names):
        import xgboost as xgb

        return xgb.DMatrix(np.asarray(matrix, dtype=np.float32), feature_names=list(feature_names),
                           missing=np.nan)

    def predict(self, model, matrix, feature_names, *, best_iteration=None, columns=None):
        kw = {"iteration_range": (0, int(best_iteration) + 1)} if best_iteration is not None else {}
        return model.predict(self._matrix(matrix, feature_names), **kw)

    def save(self, model, stem):
        path = Path(f"{stem}{self.suffix}")
        model.save_model(str(path))
        return path

    def load(self, path, params=None):
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(path))
        return booster

    def feature_names(self, model):
        return list(model.feature_names or [])

    def importance(self, model, feature_names):
        return {k: float(v) for k, v in model.get_score(importance_type="gain").items()}

    def contributions(self, model, matrix, feature_names, *, best_iteration=None):
        kw = {"iteration_range": (0, int(best_iteration) + 1)} if best_iteration is not None else {}
        return model.predict(self._matrix(matrix, feature_names), pred_contribs=True, **kw)

    def version(self) -> str:
        import xgboost

        return f"xgboost {xgboost.__version__}"


def _ugboost() -> Any:
    try:
        import ugboost
    except ImportError as exc:
        raise ImportError("ugboost is not installed here - it is in the private environment; "
                          "set model.family to xgboost to run elsewhere") from exc
    return ugboost


@model_family("ugboost", label="ugboost",
              help="Uplift gradient boosting with a treatment and shape constraints (private env)")
class UGBoost(ModelFamily):
    """``model.params`` is ugboost.Model's own (algorithm, degrees, num_trees,
    max_depth, constraints, ...), plus ``target_treatment``: {target: treatment}
    as ugboost.Data takes it, and optionally ``predict``: extra arguments of
    Model.predict (e.g. treatment_focus_values). The treatment column comes from
    ``columns`` (``data.treatment``)."""
    suffix = ".pmml"
    metrics = ("aida_gini", "aida_accuracy", "aida_accuracy_deviation")   # validation.metrics

    def defaults(self, task: str) -> Dict[str, Any]:
        return {"algorithm": "ugbf", "objective": "squarederror" if task == "regression"
                else "binary:logistic"}

    @staticmethod
    def _split(params: Mapping[str, Any]) -> tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        params = dict(params)
        pairs = params.pop("target_treatment", None) or {}
        if not pairs:
            raise ValueError("ugboost needs model.params.target_treatment: {<target>: <treatment>}")
        predict = params.pop("predict", None) or {}
        for k in ("eval_metric", "seed"):          # not ugboost's
            params.pop(k, None)
        return dict(pairs), params, dict(predict)

    def _data(self, ug, matrix, feature_names, pairs, target=None, columns=None):
        frame = pd.DataFrame(np.asarray(matrix, dtype=np.float64), columns=list(feature_names))
        name = next(iter(pairs))
        treatment = pairs[name]
        if columns is None or treatment not in columns:
            raise ValueError(f"ugboost needs the treatment column {treatment!r} beside the "
                             "features - set data.treatment")
        frame[treatment] = np.asarray(columns[treatment])
        frame[name] = np.asarray(target) if target is not None else np.nan
        return ug.Data(data=frame, features=list(feature_names), target_treatment_dict=pairs)

    def fit(self, matrices, targets, feature_names, params, *, num_boost_round,
            early_stopping_rounds=None, weights=None, nthread=1, verbose_eval=0, columns=None):
        ug = _ugboost()
        pairs, model_params, predict = self._split(params)
        model_params.setdefault("num_trees", num_boost_round)
        model_params["nthread"] = nthread
        columns = columns or {}
        dtrain = self._data(ug, matrices["train"], feature_names, pairs, targets["train"],
                            columns.get("train"))
        model = ug.Model(**model_params)
        model.fit(dtrain, verbosity=verbose_eval)
        if hasattr(model, "calIBC"):
            model.calIBC(dtrain)
        model._autofe = {"pairs": pairs, "predict": predict}
        out = {split: self._predict(ug, model, m, feature_names, pairs, predict, columns.get(split))
               for split, m in matrices.items()}
        return FitResult(booster=model, predictions=out, params=dict(params))

    def _predict(self, ug, model, matrix, feature_names, pairs, predict, columns):
        data = self._data(ug, matrix, feature_names, pairs, None, columns)
        pred = model.predict(data, **predict)
        name = next(iter(pairs))
        return np.asarray(pred[f"PRED_{name}"] if isinstance(pred, pd.DataFrame) else pred, dtype=float)

    def predict(self, model, matrix, feature_names, *, best_iteration=None, columns=None):
        ug = _ugboost()
        meta = getattr(model, "_autofe", None) or {}
        if not meta.get("pairs"):
            raise ValueError("a loaded ugboost model needs its target_treatment: load it "
                             "with UGBoost.load(path, params)")
        return self._predict(ug, model, matrix, feature_names, meta["pairs"], meta.get("predict", {}),
                             columns)

    def save(self, model, stem):
        path = Path(f"{stem}{self.suffix}")
        model.save_pmml(str(path))
        if not path.exists() or path.stat().st_size == 0:
            # ugboost logs a failed write instead of raising - over 2 GiB on macOS, say
            path.unlink(missing_ok=True)
            raise RuntimeError(f"ugboost wrote no PMML to {path} - see its log for why")
        return path

    def load(self, path, params: Optional[Mapping[str, Any]] = None):
        ug = _ugboost()
        model = ug.Model()
        model.load_pmml(str(path))
        if params:
            pairs, _, predict = self._split(params)
            model._autofe = {"pairs": pairs, "predict": predict}
        return model

    def feature_names(self, model):
        return list(getattr(model, "_features", []) or [])

    def version(self) -> str:
        ug = _ugboost()
        return f"ugboost {getattr(ug, '__version__', '?')}"
