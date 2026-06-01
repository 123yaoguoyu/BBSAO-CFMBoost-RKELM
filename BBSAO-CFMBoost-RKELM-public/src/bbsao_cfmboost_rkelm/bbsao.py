"""Bidirectional Beetle Swarm Adaptive Optimization (BBSAO).

This is a concise public implementation intended for reproducible algorithmic
inspection. It keeps the core ideas used in the manuscript-level description:

1. bidirectional subpopulation cooperative search;
2. beetle-antennae-style local probing in opposite directions;
3. adaptive step-size decay from global exploration to local exploitation.

The released version optimizes generic continuous hyperparameters, and the demo
uses it to tune the RKELM kernel parameter and regularization coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class BBSAOResult:
    best_position: np.ndarray
    best_fitness: float
    history: list[float] = field(default_factory=list)


@dataclass
class BBSAO:
    """Compact BBSAO optimizer.

    Parameters
    ----------
    bounds:
        Sequence of ``(lower, upper)`` pairs in the optimization space.
    pop_size:
        Number of beetles. It is internally split into two subpopulations.
    max_iter:
        Maximum number of optimization iterations.
    step_max, step_min:
        Initial and final step-size ratios relative to the search range.
    cooperation:
        Strength of information exchange between the two subpopulations.
    random_state:
        Seed for reproducibility.
    """

    bounds: list[tuple[float, float]]
    pop_size: int = 12
    max_iter: int = 20
    step_max: float = 0.25
    step_min: float = 0.01
    cooperation: float = 0.35
    random_state: int | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        self.bounds_ = np.asarray(self.bounds, dtype=np.float64)
        if self.bounds_.ndim != 2 or self.bounds_.shape[1] != 2:
            raise ValueError("bounds must have shape (n_dims, 2).")
        if np.any(self.bounds_[:, 0] >= self.bounds_[:, 1]):
            raise ValueError("Each lower bound must be smaller than the upper bound.")
        self.pop_size = max(4, int(self.pop_size))
        self.max_iter = max(1, int(self.max_iter))
        self.rng_ = np.random.default_rng(self.random_state)

    @property
    def dim(self) -> int:
        return int(self.bounds_.shape[0])

    def _clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.bounds_[:, 0], self.bounds_[:, 1])

    def _random_unit_vectors(self, n: int) -> np.ndarray:
        D = self.rng_.normal(size=(n, self.dim))
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
        return D

    def optimize(self, objective: Callable[[np.ndarray], float]) -> BBSAOResult:
        """Maximize a continuous objective function."""
        low, high = self.bounds_[:, 0], self.bounds_[:, 1]
        span = high - low
        X = self.rng_.uniform(low, high, size=(self.pop_size, self.dim))
        fitness = np.array([float(objective(x)) for x in X], dtype=np.float64)

        best_idx = int(np.argmax(fitness))
        global_best = X[best_idx].copy()
        global_best_fit = float(fitness[best_idx])
        history = [global_best_fit]

        split = self.pop_size // 2
        groups = [np.arange(0, split), np.arange(split, self.pop_size)]

        for it in range(self.max_iter):
            progress = it / max(1, self.max_iter - 1)
            step_ratio = self.step_min + (self.step_max - self.step_min) * (1.0 - progress) ** 2
            step = step_ratio * span

            # Best individual in each subpopulation for cooperative search.
            sub_best_positions = []
            for group in groups:
                local_idx = group[int(np.argmax(fitness[group]))]
                sub_best_positions.append(X[local_idx].copy())

            directions = self._random_unit_vectors(self.pop_size)
            for group_id, group in enumerate(groups):
                opposite_best = sub_best_positions[1 - group_id]
                group_sign = 1.0 if group_id == 0 else -1.0

                for i in group:
                    d = group_sign * directions[i]
                    left = self._clip(X[i] + step * d)
                    right = self._clip(X[i] - step * d)
                    f_left = float(objective(left))
                    f_right = float(objective(right))

                    # Beetle antennae decision: move toward the better side.
                    probe_direction = d if f_left >= f_right else -d
                    cooperative_direction = opposite_best - X[i]
                    random_scale = self.rng_.uniform(0.6, 1.0)
                    candidate = X[i] + random_scale * step * probe_direction
                    candidate += self.cooperation * self.rng_.random() * cooperative_direction
                    candidate = self._clip(candidate)
                    f_candidate = float(objective(candidate))

                    if f_candidate >= fitness[i]:
                        X[i] = candidate
                        fitness[i] = f_candidate
                    elif max(f_left, f_right) > fitness[i]:
                        if f_left >= f_right:
                            X[i], fitness[i] = left, f_left
                        else:
                            X[i], fitness[i] = right, f_right

                    if fitness[i] > global_best_fit:
                        global_best = X[i].copy()
                        global_best_fit = float(fitness[i])

            history.append(global_best_fit)
            if self.verbose:
                print(f"[BBSAO] iter={it + 1:03d}/{self.max_iter}, best={global_best_fit:.6f}")

        return BBSAOResult(best_position=global_best, best_fitness=global_best_fit, history=history)
