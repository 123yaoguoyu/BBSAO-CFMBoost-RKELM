"""Regularized Kernel Extreme Learning Machine (RKELM).

The implementation is a compact, reproducible version of the base learner used
in the public demonstration code. It follows the mechanism described in the
manuscript: kernel mapping improves nonlinear separability, while the
regularization coefficient reduces overfitting risk in data-scarce settings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import LabelEncoder

from .kernels import rbf_kernel


_EPS = 1e-12


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


@dataclass
class RKELMClassifier:
    """Regularized kernel ELM classifier.

    Parameters
    ----------
    gamma:
        RBF kernel parameter. A larger value produces a more local kernel.
    C:
        Regularization coefficient. Larger ``C`` means weaker regularization.
    jitter:
        Small diagonal value used for numerical stability.

    Notes
    -----
    For unweighted training, the dual coefficients are obtained by solving
    ``(K + I/C) alpha = Y``. For sample-weighted training, this public version
    solves the weighted kernel ridge form
    ``(K + (1/C) diag(1/w)) alpha = Y``.
    """

    gamma: float = 1.0
    C: float = 1.0
    jitter: float = 1e-10

    def __post_init__(self) -> None:
        if self.gamma <= 0:
            raise ValueError("gamma must be positive.")
        if self.C <= 0:
            raise ValueError("C must be positive.")
        self.X_fit_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.label_encoder_: LabelEncoder | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RKELMClassifier":
        """Fit the RKELM classifier.

        Parameters
        ----------
        X:
            Feature matrix with shape ``(n_samples, n_features)``.
        y:
            Class labels. They may be strings or integers.
        sample_weight:
            Optional non-negative sample weights used by CFMBoost.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array.")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")

        encoder = LabelEncoder()
        y_idx = encoder.fit_transform(np.asarray(y))
        n_samples = X.shape[0]
        n_classes = len(encoder.classes_)
        Y = np.zeros((n_samples, n_classes), dtype=np.float64)
        Y[np.arange(n_samples), y_idx] = 1.0

        K = rbf_kernel(X, gamma=self.gamma)
        reg = 1.0 / self.C

        if sample_weight is None:
            diag_reg = np.full(n_samples, reg, dtype=np.float64)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if weights.shape[0] != n_samples:
                raise ValueError("sample_weight must have the same length as y.")
            if np.any(weights < 0):
                raise ValueError("sample_weight must be non-negative.")
            # Normalize to mean 1 so that C remains comparable across rounds.
            weights = weights / (np.mean(weights) + _EPS)
            diag_reg = reg / np.maximum(weights, _EPS)

        A = K + np.diag(diag_reg) + self.jitter * np.eye(n_samples)
        try:
            factor = cho_factor(A, lower=True, check_finite=False)
            alpha = cho_solve(factor, Y, check_finite=False)
        except Exception:
            alpha = np.linalg.pinv(A) @ Y

        self.X_fit_ = X.copy()
        self.alpha_ = alpha
        self.label_encoder_ = encoder
        self.classes_ = encoder.classes_
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return class scores before softmax normalization."""
        if self.X_fit_ is None or self.alpha_ is None:
            raise RuntimeError("The RKELMClassifier instance is not fitted yet.")
        X = np.asarray(X, dtype=np.float64)
        K_test = rbf_kernel(X, self.X_fit_, gamma=self.gamma)
        return K_test @ self.alpha_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class-confidence vectors for input samples."""
        return _softmax(self.decision_function(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if self.label_encoder_ is None:
            raise RuntimeError("The RKELMClassifier instance is not fitted yet.")
        proba = self.predict_proba(X)
        return self.label_encoder_.inverse_transform(np.argmax(proba, axis=1))
