"""
One-vs-one online selector, following the selector of Rook et al. (FOGA 2025).

Reference
---------
J. Rook et al., "Efficient online automated algorithm selection in the face of
data-drift in optimisation problem instances", FOGA 2025, Section 4.4.
"""

from __future__ import annotations

import itertools
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

from asf.online.base import (
    AbstractOnlineSelector,
    DriftResponses,
    Observation,
    random_argmax,
)
from asf.online.drift.abstract_detector import (
    AbstractDriftDetector,
    AbstractScalarDriftDetector,
)
from asf.online.drift.statistics import DriftStatistic
from asf.online.gate import AbstractExtraRunGate
from asf.online.prediction import PredictionRecord
from asf.online.retraining.response import RetrainResponse
from asf.selectors.abstract_model_based_selector import AbstractModelBasedSelector


class _RandomBinaryPredictor:
    """Bernoulli(0.5) predictor for pairs without any pairwise comparison."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self._rng.integers(0, 2, size=len(X))


class OnlinePairwiseSelector(AbstractOnlineSelector, AbstractModelBasedSelector):
    """
    Partial one-vs-one selector trained from parallel runs (Rook et al.).

    * **Parallel runs.** The chosen algorithm runs next to ``n_additional``
      sampled ones; the user gets the best result.
    * **Partial one-vs-one.** One classifier per pair, trained on instances
      where both ran; majority vote, ties at random. ``"paper"`` labels
      ``i >= j`` as ``i`` winning (Section 4.4) and uses Bernoulli(0.5) for
      pairs without data; ``"code"`` uses ``i > j`` and skips such pairs.
    * **Variant.** ``"paper"``: uniform or inverse-accuracy sampling of the
      extras (accuracy by ``error_estimation_folds``-fold CV, ASF's choice).
      ``"code"`` (the authors' source): least-observed, or weights
      ``1 +`` in-sample F1 error; it assumes ``maximize=True``.
    * **Initialisation.** Random choices during ``reference_period``
      (default 500 in both sources). ``"code"`` trains after
      ``reference_period + 1`` instances, as the original ``StreamAS``, and
      runs detection on that instance. A warm start (an ASF extension) skips
      the reference period.
    * **Retraining.** A drift signal triggers ``RetrainResponse`` by default
      (unless ``retrain_every`` is given): retrain on the full history
      (``window_size=None``) and refit the detector.
      ``retrain_every=k`` retrains after every ``k`` instances; ``"code"``
      follows ``StreamAS`` instead and retrains at 0-based instances ``k,
      2k, ...`` (``fixedretrain50``: 50, 100, 150, ...; the training at the
      end of a ``reference_period`` of ``k`` is the first of them).

    ``additional_strategy`` defaults to ``"error_guided"`` (paper; or
    ``"uniform"``) / ``"least_observed"`` (code; or ``"cost_based"``).
    ``accuracy_floor`` keeps inverse-accuracy weights finite. Other
    parameters: see :class:`~asf.online.base.AbstractOnlineSelector`.
    """

    PREFIX = "online_pairwise"
    RESULT_MODE = "best_of_scheduled"
    MANAGES_DETECTOR_FIT = True

    def __init__(
        self,
        model_class: Any = DecisionTreeClassifier,
        n_additional: int = 1,
        variant: Literal["paper", "code"] = "paper",
        additional_strategy: Literal[
            "error_guided", "uniform", "least_observed", "cost_based"
        ]
        | None = None,
        reference_period: int | None = None,
        detector: AbstractDriftDetector | AbstractScalarDriftDetector | None = None,
        retrain_every: int | None = None,
        error_estimation_folds: int = 5,
        accuracy_floor: float = 1e-3,
        window_size: int | None = None,
        gate: AbstractExtraRunGate | None = None,
        drift_statistic: DriftStatistic | None = None,
        drift_response: DriftResponses = None,
        **kwargs: Any,
    ) -> None:
        if drift_response is None and detector is not None and retrain_every is None:
            drift_response = RetrainResponse()
        super().__init__(
            model_class=model_class,
            window_size=window_size,
            gate=gate,
            detector=detector,
            drift_statistic=drift_statistic,
            drift_response=drift_response,
            retrain_every=retrain_every,
            **kwargs,
        )
        if variant not in ("paper", "code"):
            raise ValueError(f"Unknown variant: {variant!r}")
        if additional_strategy is None:
            additional_strategy = (
                "error_guided" if variant == "paper" else "least_observed"
            )
        allowed_strategies = (
            ("error_guided", "uniform")
            if variant == "paper"
            else ("least_observed", "cost_based")
        )
        if additional_strategy not in allowed_strategies:
            raise ValueError(f"Unknown additional_strategy: {additional_strategy!r}")
        if n_additional < 1:
            raise ValueError("n_additional must be >= 1 (at least two parallel runs).")
        self.n_additional = int(n_additional)
        self.variant = variant
        self.additional_strategy = additional_strategy
        self.reference_period = int(
            500 if reference_period is None else reference_period
        )
        self.error_estimation_folds = int(error_estimation_folds)
        self.accuracy_floor = float(accuracy_floor)

        self._rng = np.random.default_rng(self.random_state)
        self._pairs: list[tuple[int, int]] = []
        self._models: dict[tuple[int, int], Any] = {}
        self.pair_accuracy_: np.ndarray = np.empty((0, 0))
        self.pair_f1_error_: np.ndarray = np.empty((0, 0))
        self._reference_remaining = 0
        self._adapt_now = False
        self._reference_trained_at: int | None = None

    # ------------------------------------------------------------------ fit
    def _fit_initial(
        self, features: pd.DataFrame, performance: pd.DataFrame, **kwargs: Any
    ) -> None:
        m = len(self.algorithms)
        if m < 2:
            raise ValueError("Pairwise selection needs at least two algorithms.")
        if self.n_additional > m - 1:
            raise ValueError(
                f"n_additional={self.n_additional} needs >= {self.n_additional + 1} "
                f"algorithms, got {m}."
            )
        if self.variant == "code" and not self.maximize:
            raise ValueError(
                "variant='code' follows an implementation that assumes "
                "higher quality is better; pass maximize=True."
            )
        self._rng = np.random.default_rng(self.random_state)
        self._pairs = list(itertools.combinations(range(m), 2))
        self._reset_models()
        if len(features) > 0:
            self._reference_remaining = 0  # warm start (ASF extension)
        elif self.variant == "code":
            # Original StreamAS trains while processing instance
            # train_period + 1 (stream length is checked before appending).
            self._reference_remaining = self.reference_period + 1
        else:
            self._reference_remaining = self.reference_period
        self._adapt_now = False
        self._reference_trained_at = None
        if self._reference_remaining == 0:
            self._train()
            self.fit_detector()

    # -------------------------------------------------------------- online
    def _select(self, features: pd.DataFrame) -> PredictionRecord:
        m = len(self.algorithms)
        votes: np.ndarray | None = None
        if self._reference_remaining > 0:
            if self.variant == "paper":
                chosen = self._rng.choice(m, size=1 + self.n_additional, replace=False)
            else:
                primary = int(self._rng.integers(m))
                candidates = np.array([j for j in range(m) if j != primary])
                extras = self._least_observed(candidates, self.n_additional)
                chosen = np.concatenate([[primary], extras])
        else:
            votes = self._votes(features)[0]
            selected = random_argmax(votes, self._rng)
            candidates = np.array([j for j in range(m) if j != selected])
            if self.variant == "paper":
                extra = self._rng.choice(
                    candidates,
                    size=self.n_additional,
                    replace=False,
                    p=self._extra_probabilities(selected, candidates),
                )
            else:
                extra = self._code_extras(selected, candidates)
            chosen = np.concatenate([[selected], extra])
        primary = int(chosen[0])
        return PredictionRecord(
            chosen=self.algorithms[primary],
            budget=0.0,
            score=None if votes is None else float(votes[primary]),
            scores=(
                None
                if votes is None
                else {a: float(v) for a, v in zip(self.algorithms, votes)}
            ),
            candidates=tuple(self.algorithms[int(j)] for j in chosen[1:]),
        )

    def _observe(self, observation: Observation) -> None:
        self._adapt_now = True
        if self._reference_remaining > 0:
            self._reference_remaining -= 1
            if self._reference_remaining > 0:
                self._adapt_now = False
                return
            # End of the reference period: train and fit the detector.
            self._train()
            self.fit_detector()
            self._reference_trained_at = self.step_
            if self.variant == "paper":
                self._adapt_now = False
                return
            # Code variant: the original continues with ``detect()`` (and the
            # retrain check) on this very instance, so detection runs.

    def _adaptation_active(self) -> bool:
        """No detection or retraining during the reference period."""
        return self._adapt_now

    def _retrain_due(self, every: int) -> bool:
        """
        ``"code"``: as ``StreamAS.check_retrain``, which tests the number of
        *earlier* instances, so it retrains at 0-based indices ``every, 2
        every, ...`` (on data including the current instance), not after
        ``every`` instances. Not twice on the instance that ended the
        reference period (already trained).
        """
        if self.variant != "code":
            return super()._retrain_due(every)
        return (
            self.step_ >= every
            and self.step_ % every == 0
            and self._reference_trained_at != self.step_
        )

    def _retrain(self) -> None:
        """Retrain every pair classifier on the full buffer."""
        self._train()

    # ------------------------------------------------------------- internals
    def _reset_models(self) -> None:
        m = len(self.algorithms)
        self._models = (
            {p: _RandomBinaryPredictor(self._rng) for p in self._pairs}
            if self.variant == "paper"
            else {}
        )
        self.pair_accuracy_ = np.full((m, m), 0.5)
        self.pair_f1_error_ = np.full((m, m), np.nan)

    def _labels(self, perf_i: np.ndarray, perf_j: np.ndarray) -> np.ndarray:
        """Return the pairwise winner labels for the selected variant."""
        if self.variant == "code":
            # The original assumes a maximizing quality measure and uses a
            # strict comparison, so ties are assigned to the second algorithm.
            better = perf_i > perf_j
        else:
            better = perf_i >= perf_j if self.maximize else perf_i <= perf_j
        return better.astype(int)

    def _train(self) -> None:
        """(Re)train every pair classifier on the buffer."""
        assert self.buffer is not None
        X, P = self.buffer.features(), self.buffer.performance()
        self._reset_models()
        for i, j in self._pairs:
            a, b = self.algorithms[i], self.algorithms[j]
            mask = (P[a].notna() & P[b].notna()).to_numpy()
            if not mask.any():
                continue  # paper variant retains random predictor; code skips
            Xp = X.loc[mask]
            y = self._labels(P[a].to_numpy()[mask], P[b].to_numpy()[mask])
            model = self._make_model()
            model.fit(Xp, y)
            self._models[(i, j)] = model
            if self.variant == "paper":
                self.pair_accuracy_[i, j] = self.pair_accuracy_[j, i] = (
                    self._cv_accuracy(Xp, y)
                )
            else:
                error = 1.0 - f1_score(y, np.asarray(model.predict(Xp)))
                self.pair_f1_error_[i, j] = self.pair_f1_error_[j, i] = error

    def _cv_accuracy(self, X: pd.DataFrame, y: np.ndarray) -> float:
        """Out-of-fold accuracy estimate for one pair classifier."""
        folds = min(self.error_estimation_folds, len(y))
        if folds < 2:
            return 0.5
        splitter = KFold(folds, shuffle=True, random_state=self.random_state)
        correct = 0
        for train, test in splitter.split(X):
            if np.unique(y[train]).size == 1:
                pred = np.full(len(test), y[train][0])
            else:
                model = self._make_model()
                model.fit(X.iloc[train], y[train])
                pred = np.asarray(model.predict(X.iloc[test])).reshape(-1)
            correct += int((pred == y[test]).sum())
        return correct / len(y)

    def _votes(self, features: pd.DataFrame) -> np.ndarray:
        """Vote counts, shape ``(n_instances, n_algorithms)``."""
        votes = np.zeros((len(features), len(self.algorithms)))
        for (i, j), model in self._models.items():
            pred = np.asarray(model.predict(features)).reshape(-1)
            votes[pred == 1, i] += 1
            votes[pred != 1, j] += 1
        return votes

    def _extra_probabilities(
        self, selected: int, candidates: np.ndarray
    ) -> np.ndarray | None:
        """Sampling probabilities (None means uniform random sampling)."""
        if self.additional_strategy == "uniform":
            return None
        acc = np.maximum(self.pair_accuracy_[selected, candidates], self.accuracy_floor)
        weights = 1.0 / acc
        return weights / weights.sum()

    def _least_observed(self, candidates: np.ndarray, n: int) -> np.ndarray:
        """Code policy: prefer algorithms run on fewer instances."""
        assert self.buffer is not None
        perf = self.buffer.performance()
        counts = np.array([perf[self.algorithms[j]].notna().sum() for j in candidates])
        return candidates[np.argsort(counts, kind="stable")[:n]]

    def _code_extras(self, selected: int, candidates: np.ndarray) -> np.ndarray:
        """The original's least-observed or ``1 + F1 error`` sampling."""
        if self.additional_strategy == "least_observed":
            return self._least_observed(candidates, self.n_additional)
        errors = self.pair_f1_error_[selected, candidates]
        available = np.isfinite(errors)
        if not available.any():
            # The original has no fallback for an unseen pair; use
            # least-observed exploration so ASF can continue cold-starting.
            return self._least_observed(candidates, self.n_additional)
        available_candidates = candidates[available]
        weights = 1.0 + errors[available]
        weights /= weights.sum()
        # The original draws each extra independently, so repeats are possible.
        return self._rng.choice(
            available_candidates,
            size=self.n_additional,
            replace=True,
            p=weights,
        )
