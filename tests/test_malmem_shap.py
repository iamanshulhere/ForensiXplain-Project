import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def trained_malmem_model():
    from src.models.malmem_model import train_malmem_model

    rng = np.random.default_rng(31)
    features = pd.DataFrame(
        rng.normal(size=(160, 55)),
        columns=[f"feature_{index}" for index in range(55)],
    )
    labels = pd.Series(
        np.where(
            features["feature_0"] + 0.4 * features["feature_1"] > 0,
            "Malware",
            "Benign",
        )
    )
    return train_malmem_model(features, labels, random_state=42), features


def test_malmem_shap_returns_feature_contributions(trained_malmem_model):
    from src.models.malmem_shap import explain_malmem_model

    model, features = trained_malmem_model
    X_test = features.head(10)

    explanations = explain_malmem_model(
        model,
        X_test.head(10),
    )

    assert explanations.shape[0] == 10
    assert explanations.shape[1] == 55
    assert list(explanations.columns) == list(X_test.columns)
def test_malmem_shap_contains_positive_and_negative_contributions(
    trained_malmem_model,
):
    from src.models.malmem_shap import explain_malmem_model

    model, features = trained_malmem_model
    explanations = explain_malmem_model(
        model,
        features.head(100),
    )

    assert (explanations.to_numpy() > 0).any()
    assert (explanations.to_numpy() < 0).any()
