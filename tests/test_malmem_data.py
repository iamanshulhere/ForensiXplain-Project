import pandas as pd
import numpy as np
import pytest

from src.data import malmem_data
from src.data.malmem_data import load_malmem_data


@pytest.fixture
def local_malmem_data():
    if not malmem_data.DATA_PATH.exists():
        pytest.skip("Local MalMem2022 CSV is not available")


def test_malmem_has_55_model_features(local_malmem_data):
    features, target, metadata = load_malmem_data()

    assert features.shape[1] == 55
    assert target.name == "Class"
    assert "Category" in metadata.columns
    assert "Filename" in metadata.columns


def test_malmem_features_are_numeric(local_malmem_data):
    features, _, _ = load_malmem_data()

    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes)


def _synthetic_malmem():
    rng = np.random.default_rng(17)
    rows = []
    labels = []
    filenames = []
    for group_index in range(24):
        label = "Benign" if group_index < 12 else "Malware"
        vector = rng.normal(size=55)
        # Two rows from a source are exact duplicates, as can occur in exports.
        for _ in range(2):
            rows.append(vector.copy())
            labels.append(label)
            filenames.append(f"{label}-{group_index}")

    # A second source shares an exact vector with the first; the split must
    # keep these connected even though the filenames differ.
    rows[2] = rows[0].copy()
    rows[3] = rows[0].copy()
    features = pd.DataFrame(rows, columns=[f"f{i}" for i in range(55)])
    target = pd.Series(labels, name="Class")
    metadata = pd.DataFrame(
        {"Category": labels, "Filename": filenames}
    )
    return features, target, metadata


def _use_synthetic_malmem(monkeypatch):
    parts = _synthetic_malmem()
    monkeypatch.setattr(malmem_data, "load_malmem_data", lambda: parts)
    return parts
def test_malmem_split_has_no_source_or_feature_vector_leakage(monkeypatch):
    _, _, metadata = _use_synthetic_malmem(monkeypatch)
    X_train, X_test, _, _ = malmem_data.split_malmem_data(
        test_size=0.2,
        random_state=42,
    )

    train_vectors = {
        tuple(row)
        for row in X_train.to_numpy()
    }

    test_vectors = {
        tuple(row)
        for row in X_test.to_numpy()
    }

    assert train_vectors.isdisjoint(test_vectors)
    assert len(X_train) > 0
    assert len(X_test) > 0
    train_sources = set(metadata.loc[X_train.index, "Filename"])
    test_sources = set(metadata.loc[X_test.index, "Filename"])
    assert train_sources.isdisjoint(test_sources)
    assert len(X_train) + len(X_test) == len(metadata)
def test_malmem_split_is_reproducible(monkeypatch):
    _use_synthetic_malmem(monkeypatch)
    first = malmem_data.split_malmem_data(
        test_size=0.2,
        random_state=42,
    )

    second = malmem_data.split_malmem_data(
        test_size=0.2,
        random_state=42,
    )

    for first_part, second_part in zip(first, second):
        assert first_part.equals(second_part)
def test_malmem_split_contains_both_classes(monkeypatch):
    _use_synthetic_malmem(monkeypatch)
    _, _, y_train, y_test = malmem_data.split_malmem_data(
        test_size=0.2,
        random_state=42,
    )

    assert set(y_train.unique()) == {"Benign", "Malware"}
    assert set(y_test.unique()) == {"Benign", "Malware"}


def test_checked_in_dataset_cannot_support_source_isolated_holdout(local_malmem_data):
    _, target, metadata = load_malmem_data()
    assert len(target) == len(metadata)
    assert metadata.loc[target.eq("Benign"), "Filename"].nunique() == 1
    with pytest.raises(ValueError, match="fewer than two source groups"):
        malmem_data.split_malmem_data(test_size=0.2, random_state=42)
