"""Kernel functions used by RKELM.

This module intentionally contains only generic numerical routines. It does not
include any project-specific file paths, proprietary data processing rules, or
finite-element model information.
"""

from __future__ import annotations

import numpy as np


def rbf_kernel(X: np.ndarray, Y: np.ndarray | None = None, gamma: float | None = None) -> np.ndarray:
    """Compute the radial basis function kernel matrix.

    Parameters
    ----------
    X, Y:
        Two-dimensional feature matrices with shape ``(n_samples, n_features)``.
        If ``Y`` is omitted, ``K(X, X)`` is returned.
    gamma:
        RBF kernel parameter. If omitted, ``1 / n_features`` is used.

    Returns
    -------
    np.ndarray
        Kernel matrix with shape ``(X.shape[0], Y.shape[0])``.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")
    if Y is None:
        Y = X
    else:
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim != 2:
            raise ValueError("Y must be a 2-D array.")
        if X.shape[1] != Y.shape[1]:
            raise ValueError("X and Y must have the same number of features.")

    if gamma is None:
        gamma = 1.0 / max(1, X.shape[1])
    if gamma <= 0:
        raise ValueError("gamma must be positive.")

    x_norm = np.sum(X * X, axis=1)[:, None]
    y_norm = np.sum(Y * Y, axis=1)[None, :]
    dist2 = np.maximum(x_norm + y_norm - 2.0 * X @ Y.T, 0.0)
    return np.exp(-gamma * dist2)
