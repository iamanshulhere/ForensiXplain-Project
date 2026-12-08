import pandas as pd
import pytest

from src.visualization import generate_figure13 as figure13


def _prediction_fixture():
    predictions = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3", "s4"],
            "source_id": ["benign-1", "benign-2", "malware-1", "malware-2"],
            "split": ["test"] * 4,
            "y_true": ["Benign", "Benign", "Malware", "Malware"],
            "y_pred": ["Benign", "Malware", "Malware", "Malware"],
        }
    )
    manifest = {
        "dataset_sha256": "a" * 64,
        "random_state": 42,
        "split_group_column": "Filename",
        "train_source_ids": ["train-benign", "train-malware"],
        "test_source_ids": ["benign-1", "benign-2", "malware-1", "malware-2"],
        "train_sample_ids": ["t1", "t2"],
        "test_sample_ids": ["s1", "s2", "s3", "s4"],
    }
    return predictions, manifest


def test_figure13_metrics_come_from_verified_predictions():
    predictions, manifest = _prediction_fixture()
    metrics, details = figure13.calculate_verified_metrics(
        predictions, manifest, "a" * 64
    )

    assert metrics.set_index("metric")["value"].to_dict() == pytest.approx(
        {"Accuracy": 0.75, "Precision": 2 / 3, "Recall": 1.0, "F1": 0.8}
    )
    assert details["tn"] == 1
    assert details["fp"] == 1
    assert details["fn"] == 0
    assert details["tp"] == 2


def test_figure13_rejects_overlapping_source_groups():
    predictions, manifest = _prediction_fixture()
    manifest["train_source_ids"].append("benign-1")

    with pytest.raises(ValueError, match="source groups overlap"):
        figure13.calculate_verified_metrics(predictions, manifest, "a" * 64)


def test_missing_prediction_inputs_do_not_overwrite_historical_figure_artifacts(
    tmp_path, monkeypatch
):
    dataset = tmp_path / "dataset.csv"
    dataset.write_text("features\n1\n", encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    metrics_path = output_dir / "figure13_malmem_metrics.csv"
    figure_path = output_dir / "figure13_malmem_ground_truth_metrics.png"
    metrics_before = b"historical metrics\n"
    figure_before = b"historical figure"
    metrics_path.write_bytes(metrics_before)
    figure_path.write_bytes(figure_before)

    monkeypatch.setattr(figure13, "DATASET_PATH", dataset)
    monkeypatch.setattr(figure13, "PREDICTIONS_PATH", output_dir / "missing.csv")
    monkeypatch.setattr(figure13, "SPLIT_MANIFEST_PATH", output_dir / "missing.json")
    monkeypatch.setattr(figure13, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(figure13, "METRICS_PATH", metrics_path)
    monkeypatch.setattr(figure13, "FIGURE_PATH", figure_path)

    with pytest.raises(FileNotFoundError, match="No metrics or figure were written"):
        figure13.main()

    assert metrics_path.read_bytes() == metrics_before
    assert figure_path.read_bytes() == figure_before
