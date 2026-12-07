"""Score one candidate feature on the screen's rows, fast.

The screen answers a narrow question: does this column run cleanly, and does it
move the model at all? It is not the decision. The decision is made later by
`leave_one_in` over the full splits with tuning, SHAP and the verdict gates.

Two reasons it exists anyway:

* A generation loop needs feedback every round. Waiting minutes for a verdict per
  proposal would make the loop useless, and the proposer only needs a direction.
* Broken proposals should die here, with a message. A block that will not run, or
  produces values that wreck a fit, should never reach the expensive stages - and
  the reason it was rejected is exactly what the next prompt needs to say.

It deliberately uses the same estimator (:func:`validation.model.fit_booster`)
and the same parameters as the verdict, so a screen delta and a verdict delta are
the same kind of quantity. What differs is the data volume and the absence of
tuning, which is the whole point: cheap and directionally honest, not final.

The rows are the discovery config's ``screen_data``: the train and valid splits,
or rows the prepare step sampled from them. The screen fits on the first and
scores on the second - never on the rows it fit, where a boosted model rebuilds a
ratio from its own inputs and every delta reads as noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from discovery.guards import (
    check_finite,
    check_matrix_finite,
    check_redundancy,
    check_scale,
)
from discovery.sandbox import (
    CandidateError,
    apply_code,
    validate_references,
    validate_single_column,
)
from validation.model import fit_booster

__all__ = ["ScreenResult", "Screener"]


@dataclass
class ScreenResult:
    """What the screen learned about one candidate."""

    feature_name: str | None = None
    ok: bool = False
    base_score: float | None = None
    candidate_score: float | None = None
    delta: float | None = None
    error: str | None = None
    elapsed_seconds: float = 0.0
    n_rows: int = 0
    extras: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "ok": self.ok,
            "base_score": self.base_score,
            "candidate_score": self.candidate_score,
            "delta": self.delta,
            "error": self.error,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "n_rows": self.n_rows,
            **self.extras,
        }


def _safely(fn: Callable[[pd.DataFrame, str, str], float], scored: pd.DataFrame) -> float:
    """A further metric, or NaN when it cannot be computed here - one metric that
    does not fit the data never stops the screen."""
    try:
        return float(fn(scored, "y", "p"))
    except Exception:  # noqa: BLE001 - reported as no value
        return float("nan")


class Screener:
    """
    Holds the sample and the baseline, and scores candidates against it.

    The baseline is fit once and reused: it does not depend on the candidate, and
    refitting it per proposal would both waste time and let noise move the
    reference between rounds, so an identical candidate could score differently
    depending on when it arrived.
    """

    def __init__(
        self,
        train: pd.DataFrame,
        valid: pd.DataFrame,
        target: str,
        base_features: Sequence[str],
        params: Mapping[str, Any],
        *,
        score: Callable[[pd.DataFrame, str, str], float],
        num_boost_round: int = 200,
        nthread: int = 1,
        spike_factor: float = 1000.0,
        redundancy_max_abs: float | None = None,
        column_aliases: Mapping[str, str] | None = None,
        also_score: Mapping[str, Callable[[pd.DataFrame, str, str], float]] | None = None,
        family: Any = None,
        beside: Sequence[str] = (),
    ):
        # The model family the evaluation fits too (validation.families); None is
        # XGBoost through fit_booster, as before. `beside`: columns of the frames the
        # family needs next to the features (a treatment), never features.
        self.family = family
        self.beside = list(beside)
        if not len(train) or not len(valid):
            raise ValueError("the screen needs rows to fit on and rows to score on; "
                             f"got {len(train)} and {len(valid)}")
        # One frame, so a proposal's code runs once over every screen row: the
        # rows it fits on first, the rows it is scored on after them.
        self.sample = pd.concat([train, valid], ignore_index=True)
        self._train_rows = np.arange(len(train))
        self._eval_rows = np.arange(len(train), len(self.sample))
        self.target = target
        self.base_features = list(base_features)
        self.params = family.measurable(params) if family is not None else self._measurable(params)
        self.score = score
        # Further metrics read off the same fits, each reported as its own gain:
        # the agent's analyst gates a feature on Gini and capture rate at once.
        self.also_score = dict(also_score or {})
        self.num_boost_round = num_boost_round
        self.nthread = nthread
        self.spike_factor = spike_factor
        self.redundancy_max_abs = redundancy_max_abs
        self.column_aliases = dict(column_aliases or {})
        # Ranked once: the redundancy check runs per candidate, and rank-transforming
        # every base column each time would dominate a screen meant to be cheap.
        self._base_ranks = (
            self.sample[self.base_features].rank()
            if redundancy_max_abs is not None else None
        )

        self._y = self.sample[self.target].to_numpy()
        self._base_score, self._base_also = self._fit_and_score(
            self.sample[self.base_features], self.base_features
        )
        # The baseline's predictions on the held-out rows, kept from that same fit:
        # y minus them is what the base model misses, the residual a new feature
        # must carry signal on (agent.checks).
        self.base_predictions = self._last_predictions

    @staticmethod
    def _measurable(params: Mapping[str, Any]) -> dict[str, Any]:
        """
        Strip column subsampling, so a delta measures the feature and nothing else.

        With colsample_bytree < 1 the column *count* changes which columns each
        tree may consider, so adding any 96th column shifts the score even when
        it carries no information: a constant column measured -0.0055 here, and
        eight completely different indicators all measured an identical -0.0019.
        The baseline and the candidate must differ only by the feature, so the
        screen fits on all columns. Row subsampling is untouched - it does not
        depend on the column count.
        """
        adjusted = dict(params)
        for key in ("colsample_bytree", "colsample_bylevel", "colsample_bynode"):
            if adjusted.get(key, 1.0) != 1.0:
                adjusted[key] = 1.0
        return adjusted

    @property
    def base_score(self) -> float:
        return self._base_score

    @property
    def eval_rows(self) -> np.ndarray:
        """Positions in ``sample`` of the held-out rows the screen scores on."""
        return self._eval_rows

    @property
    def y(self) -> np.ndarray:
        return self._y

    def _fit_and_score(self, matrix: pd.DataFrame,
                       names: Sequence[str]) -> tuple[float, dict[str, float]]:
        """Fit on the screen's train rows, score on its held-out rows.

        The holdout is not optional. Scored in-sample, a gradient-boosted fit
        reconstructs a ratio from its own numerator and denominator, so the
        baseline already sits near its ceiling and the delta is noise: measured
        at -0.0132 for a feature worth +0.0143 against held-out rows. Only rows
        the fit did not see make the comparison mean anything.

        The eval split is named "eval" rather than "valid" on purpose - "valid"
        is what fit_booster watches for early stopping, and the screen must not
        tune itself on the rows it is scoring.
        """
        matrices = {"train": matrix.iloc[self._train_rows].to_numpy(dtype=float),
                    "eval": matrix.iloc[self._eval_rows].to_numpy(dtype=float)}
        targets = {"train": self._y[self._train_rows], "eval": self._y[self._eval_rows]}
        if self.family is None:
            fitted = fit_booster(matrices, targets, list(names), self.params,
                                 num_boost_round=self.num_boost_round, nthread=self.nthread)
        else:
            beside = ({"train": self.sample.iloc[self._train_rows][self.beside].reset_index(drop=True),
                       "eval": self.sample.iloc[self._eval_rows][self.beside].reset_index(drop=True)}
                      if self.beside else None)
            fitted = self.family.fit(matrices, targets, list(names), self.params,
                                     num_boost_round=self.num_boost_round, nthread=self.nthread,
                                     columns=beside)
        self._last_predictions = np.asarray(fitted.predictions["eval"], dtype=float)
        scored = pd.DataFrame(
            {"y": self._y[self._eval_rows], "p": fitted.predictions["eval"]}
        )
        also = {key: _safely(fn, scored) for key, fn in self.also_score.items()}
        return float(self.score(scored, "y", "p")), also

    def evaluate(self, code: str, reserved_names: Sequence[str] = ()) -> ScreenResult:
        """
        Run one candidate block and score it. Never raises on a bad candidate.

        Every rejection reason is returned as text rather than an exception,
        because the caller's next move is to put it in the following prompt.
        """
        import time

        started = time.perf_counter()
        result = ScreenResult(n_rows=len(self.sample))
        try:
            name = validate_single_column(code, self.sample.columns, reserved_names)
            result.feature_name = name
            validate_references(code, self.base_features, self.column_aliases)

            extended = apply_code(self.sample[self.base_features], [code])
            self._score_extended(extended, name, result)

        except CandidateError as error:
            result.error = str(error)
        except Exception as error:  # noqa: BLE001 - any failure is feedback
            result.error = f"{type(error).__name__}: {error}"

        result.elapsed_seconds = time.perf_counter() - started
        return result

    def evaluate_values(self, name: str, values: Any) -> ScreenResult:
        """
        Score a column computed elsewhere, one value per screen row, in order.

        For code the screen cannot run in-process - an agent's script that joins
        an external source, run in a subprocess or on Spark. The guards and the
        fit are the same as :meth:`evaluate`'s, so the two deltas compare.
        """
        import time

        started = time.perf_counter()
        result = ScreenResult(feature_name=name, n_rows=len(self.sample))
        try:
            if name in self.sample.columns:
                raise CandidateError(f"{name!r} already exists; choose a new name")
            column = pd.Series(np.asarray(values, dtype=float), index=self.sample.index)
            if len(column) != len(self.sample):
                raise CandidateError(f"{name!r} has {len(column)} values for "
                                     f"{len(self.sample)} screen rows")
            extended = self.sample[self.base_features].assign(**{name: column})
            self._score_extended(extended, name, result)
        except CandidateError as error:
            result.error = str(error)
        except Exception as error:  # noqa: BLE001 - any failure is feedback
            result.error = f"{type(error).__name__}: {error}"
        result.elapsed_seconds = time.perf_counter() - started
        return result

    def _score_extended(self, extended: pd.DataFrame, name: str,
                        result: ScreenResult) -> None:
        """Guard the new column, then fit base + it and record the delta."""
        check_finite(extended, name, "sample")
        check_scale({"sample": extended}, name, self.spike_factor)
        if self._base_ranks is not None:
            check_redundancy(
                extended[name], self._base_ranks, name, self.redundancy_max_abs
            )
        check_matrix_finite(extended, "sample")

        features = [*self.base_features, name]
        result.base_score = self._base_score
        result.candidate_score, also = self._fit_and_score(extended[features], features)
        result.delta = result.candidate_score - result.base_score
        for key, value in also.items():
            result.extras[f"{key}_base"] = self._base_also[key]
            result.extras[f"{key}_candidate"] = value
            result.extras[f"{key}_delta"] = value - self._base_also[key]
        result.ok = True
