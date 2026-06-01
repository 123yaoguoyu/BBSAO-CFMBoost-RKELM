"""Evaluation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Return common classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(y_true, y_pred, digits=4),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def save_confusion_matrix_csv(cm: np.ndarray, output_path: str | Path) -> None:
    """Save a confusion matrix as a CSV file without requiring plotting libraries."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, cm.astype(int), fmt="%d", delimiter=",")
