"""Run a public reproduction demo for BBSAO-CFMBoost-RKELM.

Examples
--------
Synthetic demo without confidential data:
    python examples/run_public_demo.py

Run on your own tabular dataset:
    python examples/run_public_demo.py --data data/your_dataset.csv --label-col label

Expected user-provided data format:
    - each row is one sample;
    - feature columns are ground motion intensity measures or other numerical features;
    - one column contains the damage-state label, e.g., F0, F1, ..., F4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score

from bbsao_cfmboost_rkelm import CFMBoostRKELM
from bbsao_cfmboost_rkelm.data_utils import load_tabular_dataset
from bbsao_cfmboost_rkelm.metrics import evaluate_classifier, save_confusion_matrix_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public BBSAO-CFMBoost-RKELM demo")
    parser.add_argument("--data", type=str, default=None, help="Optional CSV/XLSX dataset path.")
    parser.add_argument("--label-col", type=str, default="label", help="Name of the label column.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for result files.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--n-estimators", type=int, default=3, help="Number of CFMBoost rounds.")
    parser.add_argument("--bbsao-pop-size", type=int, default=6, help="BBSAO population size.")
    parser.add_argument("--bbsao-max-iter", type=int, default=4, help="BBSAO iterations per boosting round.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names = load_tabular_dataset(
        data_path=args.data,
        label_col=args.label_col,
        random_state=args.seed,
    )

    model = CFMBoostRKELM(
        n_estimators=args.n_estimators,
        bbsao_pop_size=args.bbsao_pop_size,
        bbsao_max_iter=args.bbsao_max_iter,
        random_state=args.seed,
        verbose=True,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results = evaluate_classifier(y_test, y_pred)

    print("\nTest accuracy:", f"{accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification report:\n", results["classification_report"])
    print("Confusion matrix:\n", results["confusion_matrix"])

    save_confusion_matrix_csv(results["confusion_matrix"], output_dir / "confusion_matrix.csv")
    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(model.training_history_, f, indent=2)
    with open(output_dir / "feature_names.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(feature_names))

    print(f"\nResults saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
