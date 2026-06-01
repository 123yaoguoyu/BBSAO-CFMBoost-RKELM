"""CFMBoost ensemble with BBSAO-optimized RKELM base learners.

The public implementation preserves the key workflow described in the paper:

- RKELM constructs a regularized nonlinear decision boundary;
- BBSAO adaptively searches the kernel and regularization parameters;
- CFMBoost updates sample weights based on class-confidence vectors and a
  pseudo-loss so that subsequent base learners focus on easily confused samples.

This file is designed for review and reproducibility. It intentionally avoids
project-specific preprocessing, finite-element modeling code, and private data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder

from .bbsao import BBSAO
from .rkelm import RKELMClassifier


_EPS = 1e-12


def _weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / (np.sum(weights) + _EPS))


def _safe_log_proba(proba: np.ndarray) -> np.ndarray:
    return np.log(np.clip(proba, _EPS, 1.0))


@dataclass
class CFMBoostRKELM:
    """Confusion-focused multi-class boosting with RKELM base learners.

    Parameters
    ----------
    n_estimators:
        Number of boosted RKELM base learners.
    bbsao_pop_size, bbsao_max_iter:
        Public/demo-scale BBSAO search budget. Increase them for full experiments.
    log10_gamma_bounds, log10_C_bounds:
        Search bounds for ``gamma`` and ``C`` in log10 space.
    val_ratio:
        Internal validation ratio used by BBSAO to evaluate each candidate.
    learning_rate:
        Weight-update strength in CFMBoost.
    class_focus:
        Strength of class-level confusion emphasis. Larger values increase the
        weights of samples from classes with higher average pseudo-loss.
    random_state:
        Seed for reproducibility.
    """

    n_estimators: int = 5
    bbsao_pop_size: int = 10
    bbsao_max_iter: int = 8
    log10_gamma_bounds: tuple[float, float] = (-3.0, 1.0)
    log10_C_bounds: tuple[float, float] = (-2.0, 4.0)
    val_ratio: float = 0.25
    learning_rate: float = 0.8
    class_focus: float = 1.0
    random_state: int | None = 42
    verbose: bool = True

    estimators_: list[RKELMClassifier] = field(default_factory=list, init=False)
    estimator_weights_: list[float] = field(default_factory=list, init=False)
    estimator_params_: list[dict[str, float]] = field(default_factory=list, init=False)
    training_history_: list[dict[str, Any]] = field(default_factory=list, init=False)
    label_encoder_: LabelEncoder | None = field(default=None, init=False)
    classes_: np.ndarray | None = field(default=None, init=False)

    def _encode_y(self, y: np.ndarray) -> np.ndarray:
        self.label_encoder_ = LabelEncoder()
        y_idx = self.label_encoder_.fit_transform(np.asarray(y))
        self.classes_ = self.label_encoder_.classes_
        return y_idx

    def _fit_candidate(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        w_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        log_params: np.ndarray,
    ) -> float:
        gamma = 10.0 ** float(log_params[0])
        C = 10.0 ** float(log_params[1])
        clf = RKELMClassifier(gamma=gamma, C=C)
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        proba = clf.predict_proba(X_val)
        true_conf = proba[np.arange(len(y_val)), y_val]
        pred = np.argmax(proba, axis=1)

        # Confidence-driven pseudo-loss: samples with low confidence for the
        # true class are treated as difficult, even if they are not strictly
        # misclassified. Misclassified samples receive a mild additional penalty.
        difficulty = 1.0 - true_conf
        difficulty += 0.25 * (pred != y_val).astype(float)
        pseudo_loss = float(np.mean(np.clip(difficulty, 0.0, 1.0)))
        return 1.0 - pseudo_loss

    def _optimize_base_params(
        self,
        X: np.ndarray,
        y_idx: np.ndarray,
        sample_weight: np.ndarray,
        seed: int,
    ) -> tuple[float, float, float, list[float]]:
        # Use a fixed validation split at each boosting round. The objective is
        # computed with the current CFMBoost sample weights.
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=self.val_ratio, random_state=seed)
        train_idx, val_idx = next(splitter.split(X, y_idx))
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y_idx[train_idx], y_idx[val_idx]
        w_tr = sample_weight[train_idx]

        def objective(log_params: np.ndarray) -> float:
            try:
                return self._fit_candidate(X_tr, y_tr, w_tr, X_val, y_val, log_params)
            except Exception:
                return -1.0

        optimizer = BBSAO(
            bounds=[self.log10_gamma_bounds, self.log10_C_bounds],
            pop_size=self.bbsao_pop_size,
            max_iter=self.bbsao_max_iter,
            random_state=seed,
            verbose=False,
        )
        result = optimizer.optimize(objective)
        gamma = 10.0 ** float(result.best_position[0])
        C = 10.0 ** float(result.best_position[1])
        return gamma, C, result.best_fitness, result.history

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CFMBoostRKELM":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D feature matrix.")
        y_idx = self._encode_y(y)
        n_samples = X.shape[0]
        n_classes = len(np.unique(y_idx))
        if n_classes < 2:
            raise ValueError("At least two classes are required.")

        rng = np.random.default_rng(self.random_state)
        sample_weight = np.ones(n_samples, dtype=np.float64) / n_samples

        self.estimators_.clear()
        self.estimator_weights_.clear()
        self.estimator_params_.clear()
        self.training_history_.clear()

        for m in range(self.n_estimators):
            seed = int(rng.integers(0, 1_000_000))
            gamma, C, search_score, search_history = self._optimize_base_params(X, y_idx, sample_weight, seed)

            clf = RKELMClassifier(gamma=gamma, C=C)
            clf.fit(X, y_idx, sample_weight=sample_weight)
            proba = clf.predict_proba(X)
            true_conf = proba[np.arange(n_samples), y_idx]
            pred = np.argmax(proba, axis=1)

            difficulty = np.clip(1.0 - true_conf + 0.25 * (pred != y_idx), 0.0, 1.0)
            pseudo_loss = _weighted_average(difficulty, sample_weight)
            pseudo_loss = float(np.clip(pseudo_loss, 1e-6, 1.0 - 1e-6))

            # SAMME-style learner weight, but driven by confidence pseudo-loss.
            estimator_weight = self.learning_rate * (
                np.log((1.0 - pseudo_loss) / pseudo_loss) + np.log(max(1, n_classes - 1))
            )
            estimator_weight = float(max(estimator_weight, 1e-6))

            # Class-level confusion emphasis: classes with larger average
            # difficulty receive a stronger update in the next round.
            class_difficulty = np.zeros(n_classes, dtype=np.float64)
            for c in range(n_classes):
                mask = y_idx == c
                class_difficulty[c] = float(np.mean(difficulty[mask])) if np.any(mask) else 0.0
            class_factor = 1.0 + self.class_focus * class_difficulty[y_idx]

            sample_weight *= np.exp(estimator_weight * difficulty * class_factor)
            sample_weight /= np.sum(sample_weight)

            self.estimators_.append(clf)
            self.estimator_weights_.append(estimator_weight)
            self.estimator_params_.append({"gamma": gamma, "C": C})
            self.training_history_.append(
                {
                    "round": m + 1,
                    "gamma": gamma,
                    "C": C,
                    "pseudo_loss": pseudo_loss,
                    "estimator_weight": estimator_weight,
                    "bbsao_score": search_score,
                    "bbsao_history": search_history,
                    "train_accuracy": float(accuracy_score(y_idx, pred)),
                }
            )

            if self.verbose:
                print(
                    f"[CFMBoost] round={m + 1:02d}/{self.n_estimators}, "
                    f"gamma={gamma:.4g}, C={C:.4g}, pseudo_loss={pseudo_loss:.4f}, "
                    f"train_acc={accuracy_score(y_idx, pred):.4f}"
                )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.estimators_:
            raise RuntimeError("The CFMBoostRKELM model is not fitted yet.")
        X = np.asarray(X, dtype=np.float64)
        agg = None
        total_weight = np.sum(self.estimator_weights_) + _EPS
        for weight, clf in zip(self.estimator_weights_, self.estimators_):
            log_p = _safe_log_proba(clf.predict_proba(X))
            agg = weight * log_p if agg is None else agg + weight * log_p
        agg /= total_weight
        exp_scores = np.exp(agg - np.max(agg, axis=1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.label_encoder_ is None:
            raise RuntimeError("The CFMBoostRKELM model is not fitted yet.")
        proba = self.predict_proba(X)
        y_idx = np.argmax(proba, axis=1)
        return self.label_encoder_.inverse_transform(y_idx)
