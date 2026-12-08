from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


DATA_PATH = Path("datasets/MalMem2022/MalMem2022.csv")

TARGET_COLUMN = "Class"

METADATA_COLUMNS = [
    "Category",
    "Filename",
]


def load_malmem_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"MalMem2022 dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    for column in METADATA_COLUMNS:
        if column not in df.columns:
            raise ValueError(
                f"Missing metadata column: {column}"
            )

    excluded_columns = [
        TARGET_COLUMN,
        *METADATA_COLUMNS,
    ]

    feature_columns = [
        column
        for column in df.columns
        if column not in excluded_columns
    ]

    if len(feature_columns) != 55:
        raise ValueError(
            f"Expected 55 model features, found {len(feature_columns)}"
        )

    features = df[feature_columns].copy()
    target = df[TARGET_COLUMN].copy()
    metadata = df[METADATA_COLUMNS].copy()

    return features, target, metadata


def split_malmem_data(test_size=0.2, random_state=42):
    """Create a source- and duplicate-feature-isolated holdout.

    A source group is kept entirely within one partition. Exact duplicate
    feature vectors are also linked across source IDs so copies cannot cross
    the holdout boundary. The checked-in CIC-MalMem format may not provide
    usable source identifiers for every class; in that case this function
    fails closed instead of silently creating a row-level split.
    """
    features, target, metadata = load_malmem_data()

    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if not features.index.equals(target.index) or not features.index.equals(metadata.index):
        raise ValueError("MalMem features, labels, and source metadata are misaligned")
    if target.isna().any() or set(target.unique()) != {"Benign", "Malware"}:
        raise ValueError("MalMem split requires non-null Benign/Malware labels")

    source_ids = metadata["Filename"].astype("string").str.strip()
    if source_ids.isna().any() or source_ids.eq("").any():
        raise ValueError(
            "A source-isolated MalMem split requires a non-empty Filename "
            "source identifier for every sample."
        )

    source_label_counts = pd.DataFrame(
        {"source_id": source_ids, "target": target.to_numpy()}
    ).groupby("source_id", dropna=False)["target"].nunique()
    if source_label_counts.gt(1).any():
        raise ValueError("A MalMem source identifier maps to multiple labels")

    source_counts_by_class = pd.DataFrame(
        {"source_id": source_ids, "target": target.to_numpy()}
    ).groupby("target", dropna=False)["source_id"].nunique()
    insufficient = source_counts_by_class[source_counts_by_class < 2]
    if not insufficient.empty:
        labels = ", ".join(map(str, insufficient.index.tolist()))
        raise ValueError(
            "A source-isolated MalMem holdout cannot be created because "
            f"these classes have fewer than two source groups: {labels}. "
            "Supply sample-level source IDs before reporting held-out metrics."
        )

    # Union rows sharing either a source ID or an exact feature vector.
    # This prevents both source leakage and duplicate-vector leakage.
    parent = np.arange(len(features), dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    first_by_source: dict[str, int] = {}
    first_by_features: dict[int, int] = {}
    feature_hashes = pd.util.hash_pandas_object(
        features, index=False
    ).to_numpy(dtype=np.uint64)

    for index, (source_id, feature_hash) in enumerate(
        zip(source_ids.astype(str), feature_hashes)
    ):
        if source_id in first_by_source:
            union(index, first_by_source[source_id])
        else:
            first_by_source[source_id] = index

        feature_key = int(feature_hash)
        if feature_key in first_by_features:
            union(index, first_by_features[feature_key])
        else:
            first_by_features[feature_key] = index

    groups = np.asarray([find(index) for index in range(len(features))])
    splitter = GroupShuffleSplit(
        n_splits=64,
        test_size=test_size,
        random_state=random_state,
    )
    expected_classes = set(target.unique())
    for train_indices, test_indices in splitter.split(features, target, groups):
        if (
            set(target.iloc[train_indices].unique()) == expected_classes
            and set(target.iloc[test_indices].unique()) == expected_classes
        ):
            return (
                features.iloc[train_indices].copy(),
                features.iloc[test_indices].copy(),
                target.iloc[train_indices].copy(),
                target.iloc[test_indices].copy(),
            )

    raise ValueError(
        "Unable to create a deterministic source- and duplicate-feature-"
        "isolated split with every class represented in both partitions."
    )
