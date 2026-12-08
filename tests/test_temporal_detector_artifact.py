import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.anomaly import temporal_isolation_forest as detector


def test_saved_temporal_scores_and_flags_reproduce_from_feature_csv():
    if not detector.INPUT_PATH.exists():
        pytest.skip("Local M57-Jean temporal feature CSV is not available")

    result_path = detector.OUTPUT_DIR / "temporal_anomalies.csv"
    if not result_path.exists():
        pytest.skip("Saved M57-Jean temporal anomaly output is not available")

    features = pd.read_csv(detector.INPUT_PATH)
    saved = pd.read_csv(result_path)
    scoring = features.loc[features["is_first_event"].eq(0)].copy()
    X = scoring[detector.MODEL_FEATURES].copy()
    X = X.fillna(X.median(numeric_only=True))
    X_scaled = StandardScaler().fit_transform(X)

    model = IsolationForest(
        n_estimators=500,
        contamination=0.10,
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_scaled)
    expected_scores = -model.decision_function(X_scaled)
    expected_flags = model.predict(X_scaled) == -1

    actual = saved.loc[saved["temporal_anomaly_rank"].notna()].copy()
    actual = actual.set_index("logical_event_id").loc[
        scoring["logical_event_id"].astype(str)
    ]
    np.testing.assert_allclose(
        pd.to_numeric(actual["temporal_anomaly_score"]).to_numpy(),
        expected_scores,
        rtol=0,
        atol=1e-12,
    )
    actual_flags = (
        actual["temporal_predicted_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    assert actual_flags.notna().all()
    assert actual_flags.to_numpy().tolist() == expected_flags.tolist()
