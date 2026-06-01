"""Data-loading utilities for public reproduction.

The proprietary seismic damage-state dataset is not included. Users can either
run the synthetic demo or provide their own CSV/XLSX file with rows as samples,
feature columns as ground motion intensity measures, and one label column as the
damage-state class.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_tabular_dataset(
    data_path: str | Path | None,
    label_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load a tabular classification dataset and standardize features.

    If ``data_path`` is ``None``, a synthetic dataset is generated for smoke
    testing. This avoids distributing confidential structural response data.
    """
    if data_path is None:
        X, y = make_classification(
            n_samples=320,
            n_features=42,
            n_informative=24,
            n_redundant=6,
            n_classes=5,
            class_sep=1.3,
            random_state=random_state,
        )
        feature_names = [f"IM_{i + 1:02d}" for i in range(X.shape[1])]
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        if path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            raise ValueError("Only .csv, .xlsx and .xls files are supported.")
        if label_col not in df.columns:
            raise ValueError(f"label_col='{label_col}' is not in the dataset columns.")
        feature_names = [c for c in df.columns if c != label_col]
        X = df[feature_names].to_numpy(dtype=np.float64)
        y = df[label_col].to_numpy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        stratify=y_encoded,
        random_state=random_state,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, feature_names
