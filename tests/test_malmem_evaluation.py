import numpy as np
import pandas as pd


def test_malmem_evaluation_returns_expected_metrics():
    from src.models.malmem_model import train_malmem_model
    from src.models.malmem_evaluation import evaluate_malmem_model

    rng = np.random.default_rng(7)
    X_train = pd.DataFrame(
        rng.normal(size=(96, 55)),
        columns=[f"feature_{index}" for index in range(55)],
    )
    y_train = pd.Series(
        np.where(X_train["feature_0"] > 0, "Malware", "Benign")
    )
    X_test = X_train.iloc[:16].copy()
    y_test = y_train.iloc[:16].copy()

    model = train_malmem_model(
        X_train,
        y_train,
        random_state=42,
    )

    metrics = evaluate_malmem_model(
        model,
        X_test,
        y_test,
    )

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "confusion_matrix" in metrics

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1

    assert metrics["confusion_matrix"].shape == (2, 2)
