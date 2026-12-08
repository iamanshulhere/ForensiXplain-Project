"""Generate Figure 13 from verified held-out MalMem predictions only.

The previously committed figure data are retained as historical artifacts.
This generator requires prediction rows and a source-isolated split manifest;
it never substitutes labels for predictions or embeds metric constants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "MalMem2022"
DATASET_PATH = PROJECT_ROOT / "datasets" / "MalMem2022" / "MalMem2022.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "malmem_test_predictions.csv"
SPLIT_MANIFEST_PATH = OUTPUT_DIR / "malmem_split_manifest.json"
METRICS_PATH = OUTPUT_DIR / "figure13_malmem_metrics_verified.csv"
FIGURE_PATH = OUTPUT_DIR / "figure13_malmem_ground_truth_metrics_verified.png"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_verified_metrics(
    predictions: pd.DataFrame,
    manifest: dict,
    dataset_sha256: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate a held-out cohort and calculate metrics from its predictions."""
    required_columns = {"sample_id", "source_id", "split", "y_true", "y_pred"}
    missing = required_columns - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")

    required_manifest = {
        "dataset_sha256",
        "random_state",
        "split_group_column",
        "train_source_ids",
        "test_source_ids",
        "train_sample_ids",
        "test_sample_ids",
    }
    missing_manifest = required_manifest - set(manifest)
    if missing_manifest:
        raise ValueError(
            f"Split manifest is missing fields: {sorted(missing_manifest)}"
        )
    if manifest["dataset_sha256"] != dataset_sha256:
        raise ValueError("Prediction manifest dataset hash does not match the input CSV")
    if not str(manifest["split_group_column"]).strip():
        raise ValueError("Split manifest must name its source grouping column")
    sample_ids = predictions["sample_id"].astype("string").str.strip()
    if sample_ids.isna().any() or sample_ids.eq("").any() or sample_ids.duplicated().any():
        raise ValueError("Prediction sample IDs must be present and unique")
    source_ids = predictions["source_id"].astype("string").str.strip()
    if source_ids.isna().any() or source_ids.eq("").any():
        raise ValueError("Prediction source IDs must be present and non-empty")
    if set(predictions["split"].astype(str)) != {"test"}:
        raise ValueError("Metrics may be calculated only from held-out test predictions")

    train_sources = set(map(str, manifest["train_source_ids"]))
    test_sources = set(map(str, manifest["test_source_ids"]))
    if not train_sources or not test_sources:
        raise ValueError("Split manifest must contain train and test source groups")
    if train_sources & test_sources:
        raise ValueError("Train and test source groups overlap")
    prediction_sources = set(source_ids.astype(str))
    if prediction_sources != test_sources or prediction_sources & train_sources:
        raise ValueError("Prediction source groups do not match the held-out manifest")

    expected_samples = set(map(str, manifest["test_sample_ids"]))
    actual_samples = set(sample_ids.astype(str))
    if not expected_samples or actual_samples != expected_samples:
        raise ValueError("Prediction sample IDs do not match the held-out manifest cohort")
    train_samples = set(map(str, manifest["train_sample_ids"]))
    if not train_samples or train_samples & expected_samples:
        raise ValueError("Train and test sample IDs are missing or overlap")

    allowed_labels = {"Benign", "Malware"}
    y_true = predictions["y_true"].astype(str)
    y_pred = predictions["y_pred"].astype(str)
    if not set(y_true) <= allowed_labels or not set(y_pred) <= allowed_labels:
        raise ValueError("MalMem predictions must use Benign/Malware labels")

    confusion = confusion_matrix(y_true, y_pred, labels=["Benign", "Malware"])
    tn, fp, fn, tp = (int(value) for value in confusion.ravel())
    metrics = pd.DataFrame(
        [
            {"metric": "Accuracy", "value": accuracy_score(y_true, y_pred)},
            {
                "metric": "Precision",
                "value": precision_score(
                    y_true, y_pred, pos_label="Malware", zero_division=0
                ),
            },
            {
                "metric": "Recall",
                "value": recall_score(
                    y_true, y_pred, pos_label="Malware", zero_division=0
                ),
            },
            {
                "metric": "F1",
                "value": f1_score(
                    y_true, y_pred, pos_label="Malware", zero_division=0
                ),
            },
        ]
    )
    metrics["dataset_sha256"] = dataset_sha256
    metrics["random_state"] = int(manifest["random_state"])
    metrics["split_group_column"] = str(manifest["split_group_column"])
    metrics["test_samples"] = len(predictions)
    metrics["train_samples"] = len(train_samples)
    metrics["train_source_groups"] = len(train_sources)
    metrics["test_source_groups"] = len(test_sources)
    metrics["true_negatives"] = tn
    metrics["false_positives"] = fp
    metrics["false_negatives"] = fn
    metrics["true_positives"] = tp
    details = {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "test_samples": len(predictions),
        "train_samples": len(train_samples),
        "train_source_groups": len(train_sources),
        "test_source_groups": len(test_sources),
        "random_state": int(manifest["random_state"]),
    }
    return metrics, details


def load_verified_metrics() -> tuple[pd.DataFrame, dict[str, int]]:
    for path in (DATASET_PATH, PREDICTIONS_PATH, SPLIT_MANIFEST_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Verified MalMem Figure 13 input is missing: {path}. "
                "No metrics or figure were written."
            )
    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    return calculate_verified_metrics(predictions, manifest, _sha256(DATASET_PATH))


def main() -> None:
    metrics, details = load_verified_metrics()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(metrics["metric"], metrics["value"])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Figure 13. MalMem2022 held-out classification metrics")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, metrics["value"]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.00015,
            f"{value:.6f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    figure.tight_layout()
    figure.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(f"Test samples: {details['test_samples']}")
    print(
        f"Source groups: train={details['train_source_groups']}, "
        f"test={details['test_source_groups']}"
    )
    print(f"Metrics: {METRICS_PATH}")
    print(f"Figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
