"""Model families and a use case's plug-ins: the pipeline fits whatever family the
config names - a use case's own, or ugboost (here a stand-in: it is only installed
in the private environment)."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from validation.config import Config
from validation import plugins

pytest.importorskip("xgboost")

from synthetic import make_frame, split_by_column  # noqa: E402
from validation.pipeline import Pipeline  # noqa: E402

PLUGIN = '''
import numpy as np
from pathlib import Path
from validation.families import ModelFamily
from validation.model import FitResult
from validation.plugins import metric, model_family, statistic


@model_family("ridge", label="Least squares")
class Ridge(ModelFamily):
    suffix = ".npy"

    def fit(self, matrices, targets, feature_names, params, *, num_boost_round, early_stopping_rounds=None,
            weights=None, nthread=1, verbose_eval=0, columns=None):
        x = np.nan_to_num(matrices["train"])
        coef = np.linalg.lstsq(np.c_[x, np.ones(len(x))], targets["train"], rcond=None)[0]
        return FitResult(booster=coef, params=dict(params), predictions={
            s: self.predict(coef, m, feature_names) for s, m in matrices.items()})

    def predict(self, model, matrix, feature_names, *, best_iteration=None, columns=None):
        return np.c_[np.nan_to_num(matrix), np.ones(len(matrix))] @ model

    def save(self, model, stem):
        np.save(f"{stem}.npy", model)
        return Path(f"{stem}.npy")

    def load(self, path, params=None):
        return np.load(path)

    def contributions(self, model, matrix, feature_names, *, best_iteration=None):
        return np.nan_to_num(matrix) * model[:-1]

    def version(self):
        return "ridge 1"


@metric("neg_mae", label="-MAE")
def neg_mae(df, y, p):
    return -float((df[y] - df[p]).abs().mean())


@statistic("max_diff", label="Max difference")
def max_diff(pos, neg):
    return float(pos.max() - neg.max())
'''


@pytest.fixture(scope="module")
def frames():
    out = split_by_column(make_frame(n_rows=3_000, seed=5))
    rng = np.random.default_rng(1)
    for frame in out.values():
        frame["trt"] = rng.integers(0, 3, len(frame)) * 1000.0
    return out


def _config(tmp_path, family, plugin_paths=(), **model):
    return Config.from_dict({
        "run": {"name": "fam", "output_dir": str(tmp_path / "out"), "n_jobs": 1, "log_level": "ERROR"},
        "data": {"target": "y", "id_cols": ["row_id"], **({"treatment": "trt"} if family == "ugboost" else {})},
        "features": {"base_prefix": "old_", "new_prefix": "new_"},
        "feature_selection": {"enabled": False},
        "model": {"family": family, "num_boost_round": 20, "variants": ["base", "base_plus_new"],
                  "base_cache_dir": str(tmp_path / "base_cache"), **model},
        "analysis": {"shap": {"enabled": True, "sample_size": 300}},
        "verdict": {"enabled": False},
        "plugins": list(plugin_paths),
    })


def test_a_use_cases_plugins_file_adds_a_family_a_metric_and_a_statistic(frames, tmp_path):
    path = tmp_path / "metrics.py"
    path.write_text(PLUGIN)
    cfg = _config(tmp_path, "ridge", [str(path)], tuning={"enabled": True, "n_trials": 2,
                                                          "metric": "neg_mae", "tune_on": "base"})
    cfg.validate()
    described = plugins.describe()
    assert {"name": "ridge", "source": str(path)}.items() <= next(
        f for f in described["families"] if f["name"] == "ridge").items()
    assert {"neg_mae", "adj_gini"} <= {m["name"] for m in described["metrics"]}
    assert "max_diff" in {s["name"] for s in described["statistics"]}
    result = Pipeline(cfg).run(frames=frames)
    assert not [m.error for m in result.models if m.error]
    assert {m.name: m.model_path.endswith(".npy") for m in result.models} == {"base": True, "base_plus_new": True}
    # SHAP-like ranks from the family's own contributions
    shap = result.analysis.shap_ranking
    assert set(shap["variant"]) == {"base", "base_plus_new"} and shap["shap_rank"].min() == 1
    # The base is kept and reused next time - its model file under its own suffix
    again = Pipeline(_config(tmp_path, "ridge", [str(path)], tuning={
        "enabled": True, "n_trials": 2, "metric": "neg_mae", "tune_on": "base"})).run(frames=frames)
    base = next(m for m in again.models if m.name == "base")
    assert base.reused and base.model_path.endswith("base.npy")


def test_an_unknown_family_is_refused_with_the_registered_ones():
    with pytest.raises(ValueError, match="no model family 'lightgbm' - registered: .*'xgboost'"):
        Config.from_dict({"model": {"family": "lightgbm"}}).validate()


def test_the_group_statistics_compare_positive_and_negative():
    from validation.statistics import compare

    out = compare(pd.Series([3.0, 4.0, 5.0, None]), pd.Series([1.0, 2.0, 3.0]))
    assert out["mean_diff"] == pytest.approx(2.0) and out["separation"] == pytest.approx(8 / 9)
    assert out["missing_pos"] == pytest.approx(0.25) and out["n_neg"] == 3
    # The separating threshold: every positive reacts at 3 and above, a third of the negatives.
    assert out["cutoff"] == 3.0 and out["cutoff_side"] == ">="
    assert out["react_pos"] == pytest.approx(1.0) and out["react_neg"] == pytest.approx(1 / 3)
    # Positives below: the threshold reads the other way.
    low = compare(pd.Series([1.0, 1.5, 2.0, 9.0]), pd.Series([5.0, 6.0, 7.0, 8.0]))
    assert low["cutoff_side"] == "<=" and low["cutoff"] == 2.0
    assert low["react_pos"] == pytest.approx(0.75) and low["react_neg"] == 0.0


@pytest.fixture
def fake_ugboost(monkeypatch):
    """ugboost's surface as the use case calls it: Data, Model(fit, calIBC, predict,
    save_pmml, load_pmml, _features) - a linear stand-in."""
    mod = types.ModuleType("ugboost")
    mod.__version__ = "stand-in"
    seen = {}

    class Data:
        def __init__(self, data, features, target_treatment_dict):
            self.data, self.features, self.pairs = data, list(features), dict(target_treatment_dict)

    class Model:
        def __init__(self, **params):
            self.params = params
            if params:                                  # a model built to train, not to load
                seen["params"] = params

        def fit(self, data, verbosity=0):
            target, treatment = next(iter(data.pairs.items()))
            x = np.c_[np.nan_to_num(data.data[data.features].to_numpy()), data.data[treatment]]
            self.coef = np.linalg.lstsq(np.c_[x, np.ones(len(x))], data.data[target], rcond=None)[0]
            self._features = data.features

        def calIBC(self, data):
            seen["ibc"] = True

        def predict(self, data, **kw):
            target, treatment = next(iter(data.pairs.items()))
            x = np.c_[np.nan_to_num(data.data[data.features].to_numpy()), data.data[treatment]]
            seen["predict"] = kw
            return pd.DataFrame({f"PRED_{target}": np.c_[x, np.ones(len(x))] @ self.coef})

        def save_pmml(self, path, verbosity=0):
            np.save(path + ".npy", self.coef)
            open(path, "w").write(",".join(self._features))

        def load_pmml(self, path):
            self.coef = np.load(path + ".npy")
            self._features = open(path).read().split(",")

    mod.Data, mod.Model = Data, Model
    monkeypatch.setitem(sys.modules, "ugboost", mod)
    return seen


def test_ugboost_trains_with_its_treatment_and_is_saved_as_pmml(frames, tmp_path, fake_ugboost):
    cfg = _config(tmp_path, "ugboost", params={
        "target_treatment": {"y": "trt"}, "algorithm": "ugbf", "degrees": [2], "max_depth": 3,
        "constraints": [{"target": "y", "treatment": "trt", "type": "concave_ascending"}],
        "predict": {"treatment_focus_values": {"y": [1000, 2000]}}})
    cfg.validate()
    result = Pipeline(cfg).run(frames=frames)
    assert not [m.error for m in result.models if m.error]
    assert all(m.model_path.endswith(".pmml") for m in result.models)
    assert fake_ugboost["params"]["num_trees"] == 20 and fake_ugboost["ibc"]
    assert fake_ugboost["params"]["constraints"][0]["type"] == "concave_ascending"
    assert "target_treatment" not in fake_ugboost["params"]                   # ugboost.Data's, not Model's
    assert fake_ugboost["predict"] == {"treatment_focus_values": {"y": [1000, 2000]}}
    assert result.analysis.shap_ranking.empty                                 # no contributions: no ranks
    # Scored again from the saved file, with the treatment beside the features
    from validation.families import UGBoost

    fam, base = UGBoost(), next(m for m in result.models if m.name == "base")
    model = fam.load(base.model_path, cfg.model.params)
    test = frames["test"]
    scores = fam.predict(model, test[base.features].to_numpy(), fam.feature_names(model),
                         columns=test[["trt"]].reset_index(drop=True))
    assert np.allclose(scores, base.predictions["test"])


# The analyst's transfer tool, as the tools folder holds it - a bucket that is a folder.
FAKE_TRANSFER = '''
import shutil
from pathlib import Path

BUCKET = Path(__file__).parent / "bucket"
SENT = []

def _at(uri):
    return BUCKET / uri.removeprefix("gs://")

def upload_to_gcs(path, obj, overwrite=None):
    dest = _at(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "save_pmml"):
        obj.save_pmml(str(dest))
        SENT.append(("model", path))
    else:
        shutil.copyfile(obj, dest)
        SENT.append(("file", path))

def download_from_gcs(path, local_path=None, overwrite=True):
    for side in ("", ".npy"):
        if _at(path + side).exists():
            shutil.copyfile(_at(path + side), str(local_path) + side)
    return str(local_path)
'''


def _store(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "gcs_transfer_tool.py").write_text(FAKE_TRANSFER)
    sys.modules.pop("gcs_transfer_tool", None)
    return tools, {"uri": "gs://a-bucket/models", "tools_path": str(tools)}


def test_a_ugboost_model_goes_to_the_bucket_with_a_pointer_left_here(frames, tmp_path, fake_ugboost, monkeypatch):
    tools, store = _store(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "ugboost", store=store, params={"target_treatment": {"y": "trt"}})
    cfg.validate()
    result = Pipeline(cfg).run(frames=frames)
    assert not [m.error for m in result.models if m.error]
    # Streamed up - no model file kept here, a pointer in its place.
    import gcs_transfer_tool

    assert {kind for kind, _ in gcs_transfer_tool.SENT} == {"model"}
    assert all(m.model_path.endswith(".pmml.gcs") for m in result.models)
    assert not list((tmp_path / "out").rglob("*.pmml"))
    base = next(m for m in result.models if m.name == "base")
    uri = Path(base.model_path).read_text().strip()
    assert uri.startswith("gs://a-bucket/models/") and uri.endswith("base.pmml")
    assert (tools / "bucket" / uri.removeprefix("gs://")).exists()
    # Scored again from the bucket, as inference does.
    from validation import model_store
    from validation.families import UGBoost, model_file

    fam = UGBoost()
    found = model_file(Path(base.model_path).parent, "base")
    model = model_store.load(fam, found, cfg.model.store, cfg.model.params)
    test = frames["test"]
    scores = fam.predict(model, test[base.features].to_numpy(), fam.feature_names(model),
                         columns=test[["trt"]].reset_index(drop=True))
    assert np.allclose(scores, base.predictions["test"])
    # The kept base is the pointer too: a second run reuses it.
    cfg.run.output_dir = str(tmp_path / "out2")
    again = Pipeline(cfg).run(frames=frames)
    kept = next(m for m in again.models if m.name == "base")
    assert kept.reused and kept.model_path.endswith("base.pmml.gcs")
    assert Path(kept.model_path).read_text().strip() == uri


def test_an_xgboost_model_in_the_bucket_is_fetched_for_its_shap(frames, tmp_path, monkeypatch):
    tools, store = _store(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "xgboost", store=store)
    cfg.validate()
    result = Pipeline(cfg).run(frames=frames)
    import gcs_transfer_tool

    assert {kind for kind, _ in gcs_transfer_tool.SENT} == {"file"}      # saved aside, then sent
    assert all(m.model_path.endswith(".json.gcs") for m in result.models)
    assert not result.analysis.shap_ranking.empty


def test_a_store_without_its_tool_says_where_to_point():
    from validation import model_store
    from validation.config import StoreConfig

    with pytest.raises(ImportError, match="tools_path"):
        model_store.save(None, None, Path("x/base"), StoreConfig(uri="gs://b/p"))


def test_ugboost_says_what_it_needs(frames, tmp_path, fake_ugboost):
    from validation.families import UGBoost

    with pytest.raises(ValueError, match="target_treatment"):
        UGBoost().fit({"train": np.zeros((3, 1))}, {"train": np.zeros(3)}, ["a"], {},
                      num_boost_round=5)
    with pytest.raises(ValueError, match="data.treatment"):
        UGBoost().fit({"train": np.zeros((3, 1))}, {"train": np.zeros(3)}, ["a"],
                      {"target_treatment": {"y": "trt"}}, num_boost_round=5)


def test_without_ugboost_installed_the_message_says_where_it_is(monkeypatch):
    from validation.families import UGBoost

    monkeypatch.setitem(sys.modules, "ugboost", None)
    with pytest.raises(ImportError, match="private environment"):
        UGBoost().version()


def test_the_screen_fits_the_same_family(frames, fake_ugboost):
    from discovery.screen import Screener
    from validation.families import UGBoost
    from validation.metrics import calc_adj_gini

    train, valid = frames["train"].head(800), frames["valid"].head(400)
    base = [c for c in train.columns if c.startswith("old_")]
    screener = Screener(train, valid, "y", base, {"target_treatment": {"y": "trt"}},
                        score=calc_adj_gini, num_boost_round=10, family=UGBoost(), beside=["trt"])
    assert np.isfinite(screener.base_score) and fake_ugboost["ibc"]


@pytest.mark.parametrize("listed", [True, False])
def test_the_agents_screen_keeps_the_treatment_beside_the_features(frames, tmp_path, fake_ugboost, listed):
    """The agent's screen rows keep the treatment for the fits - whether the base
    features are listed or taken as every numeric column - but never as a feature,
    and the scripts never read it."""
    from agent.workspace import Workspace

    paths = {}
    for split, rows in (("train", 800), ("valid", 400)):
        paths[split] = str(tmp_path / f"screen_{split}.csv")
        frames[split].head(rows).to_csv(paths[split], index=False)
    base = [c for c in frames["train"].columns if c.startswith("old_")]
    cfg = Config.from_dict({
        "data": {"target": "y", "id_cols": ["row_id"], "treatment": "trt"},
        "features": {"base": [*base, "trt"] if listed else [],
                     "exclude": [] if listed else [c for c in frames["train"].columns
                                                   if c.startswith("new_") or c == "split"]},
        "model": {"task": "regression", "family": "ugboost", "num_boost_round": 10,
                  "params": {"target_treatment": {"y": "trt"}}},
        "discovery": {"screen_paths": paths, "screen_boost_rounds": 3},
        "agent": {"run_dir": str(tmp_path / "agent")}})
    ws = Workspace.from_config(cfg)
    assert "trt" in ws.screen.columns and "trt" not in ws.base_features
    assert np.isfinite(ws.screener.base_score) and fake_ugboost["ibc"]
    # The evaluation's trees, not screen_boost_rounds: the screen fits its very model.
    assert ws.screener.num_boost_round == 10 and fake_ugboost["params"]["num_trees"] == 10
    assert "trt" not in pd.read_parquet(ws.write_base(tmp_path / "base.parquet")).columns


def test_the_screen_and_the_evaluation_fit_the_same_objective_and_parameters():
    """A config that gives no objective: both get the family's for the task - a
    binary model is a binary:logistic one in the screen too, not xgboost's default."""
    from validation.plugins import model_params

    cfg = Config.from_dict({"run": {"seed": 7}, "model": {"task": "binary", "params": {"eta": 0.03}}})
    params = model_params(cfg)
    assert params["objective"] == "binary:logistic" and params["eta"] == 0.03 and params["seed"] == 7
    own = Config.from_dict({"model": {"task": "binary", "params": {"objective": "binary:hinge", "seed": 1}}})
    assert model_params(own)["objective"] == "binary:hinge" and model_params(own)["seed"] == 1


def test_ugboost_measures_and_screens_on_the_aida_metrics_by_default():
    """A ugboost model: the aida Gini, accuracy and accuracy deviation, unless the
    config names its own; an xgboost model is never offered them."""
    from validation.stages.analysis import extra_metrics

    ugb = Config.from_dict({"model": {"task": "regression", "family": "ugboost"}})
    aida = ["aida_gini", "aida_accuracy", "aida_accuracy_deviation"]
    # Accuracy's gain always shows, beside the family's metrics.
    assert plugins.default_metrics(ugb) == aida and extra_metrics(ugb) == ["accuracy", *aida]
    assert set(aida) <= set(plugins.metrics_for("regression", "ugboost"))
    assert plugins.improvement("aida_accuracy_deviation", 0.3, 0.2) > 0        # lower is better
    own = Config.from_dict({"model": {"task": "regression", "family": "ugboost"},
                            "analysis": {"metrics": ["aida_gini"]}})
    # The verdict's metrics (the screen's: aida) are measured too, whatever the page lists.
    assert extra_metrics(own) == ["accuracy", "aida_gini", "aida_accuracy", "aida_accuracy_deviation"]
    xgb = Config.from_dict({"model": {"task": "regression"}})
    assert plugins.default_metrics(xgb) is None
    assert not set(aida) & set(plugins.metrics_for("regression", "xgboost")) and "rmse" in extra_metrics(xgb)


def test_accuracy_deviation_does_not_punish_a_model_that_ranks_better():
    """The same small miss in every decile reads as even, however well the model
    ranks - a better model empties the low deciles, and a miss scaled by each
    decile's own rate would blow up there. One decile badly off reads as uneven."""
    from validation.metrics import calc_accuracy_deviation

    rng = np.random.default_rng(1)
    risk = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(risk * 2 - 3)))).astype(float)
    even, uneven = [], []
    for w in (0.3, 0.9):                                      # weak and strong ranking
        s = w * risk + np.sqrt(1 - w * w) * rng.normal(size=20000)
        df = pd.DataFrame({"y": y, "s": s})
        df["bin"] = pd.qcut(df["s"].rank(method="first"), 10, labels=False)
        df["p"] = df.groupby("bin")["y"].transform("mean") + 0.005 + df["s"] * 1e-6
        even.append(calc_accuracy_deviation(df, "y", "p"))
        uneven.append(calc_accuracy_deviation(df.assign(p=df["p"] + (df["bin"] == 9) * 0.05), "y", "p"))
    assert max(even) < 0.01 and min(uneven) > 0.1


def test_an_older_evaluation_gets_accuracys_gain_from_its_report(tmp_path):
    """Evaluations from before accuracy's gain was kept: it is read back from the
    per-split metrics the report wrote."""
    from agent.evaluate import _accuracy_gains

    pd.DataFrame({"variant": ["base", "base", "loi__f"], "split": ["test", "valid", "test"],
                  "accuracy": [0.80, 0.70, 0.85]}).to_csv(tmp_path / "metrics_by_variant_split.csv", index=False)
    gains = _accuracy_gains({"output_dir": str(tmp_path)})
    assert gains["base"] == 0 and abs(gains["loi__f"] - 0.05) < 1e-9
    assert _accuracy_gains({"output_dir": str(tmp_path / "none")}) == {}


def test_a_metric_gain_on_the_results_is_made_from_the_two_values():
    """A deviation that falls is a gain (+), one that rises a loss (-) - read from the
    model's and base's values, whatever an evaluation stored as the gain."""
    from agent.evaluate import _improvement

    base = {"accuracy_deviation_test": 0.31, "accuracy_test": 0.80}
    fell = {"accuracy_deviation_test": 0.29, "accuracy_deviation_gain_test": -0.02, "accuracy_test": 0.82}
    assert _improvement("accuracy_deviation", fell, base) == pytest.approx(0.02)
    assert _improvement("accuracy", fell, base) == pytest.approx(0.02)
    rose = {"accuracy_deviation_test": 0.40}
    assert _improvement("accuracy_deviation", rose, base) == pytest.approx(-0.09)


def test_a_booster_starts_from_the_default_rate_so_an_early_stop_stays_calibrated():
    # From xgboost 1.x's 0.5, a fit early stopping ends after a few trees still scores
    # far above a 6% rate - and accuracy, a calibration metric, goes negative.
    import numpy as np
    import pandas as pd

    from validation.metrics import calc_accuracy
    from validation.model import fit_booster

    rng = np.random.default_rng(0)
    x, xv = rng.normal(size=(8000, 3)), rng.normal(size=(2000, 3))
    rate = lambda m: 1 / (1 + np.exp(3 - m[:, 0]))                       # noqa: E731
    y, yv = (rng.random(8000) < rate(x)).astype(float), (rng.random(2000) < rate(xv)).astype(float)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "eta": 0.05, "max_depth": 3}
    fit = fit_booster({"train": x, "valid": xv}, {"train": y, "valid": yv}, ["a", "b", "c"], params,
                      num_boost_round=300, early_stopping_rounds=30)
    pred = fit.predictions["valid"]
    assert abs(pred.mean() - y.mean()) < 0.01                       # the rate it was trained on
    assert calc_accuracy(pd.DataFrame({"y": yv, "p": pred}), "y", "p") > 0     # from 0.5 it is negative
