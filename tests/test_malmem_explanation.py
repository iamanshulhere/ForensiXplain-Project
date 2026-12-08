import numpy as np
import pandas as pd


def test_malmem_explanation_returns_top_features():
    from src.models.malmem_model import train_malmem_model
    from src.models.malmem_shap import explain_malmem_model
    from src.models.malmem_explanation import generate_malmem_explanations

    rng = np.random.default_rng(13)
    X_train = pd.DataFrame(
        rng.normal(size=(128, 55)),
        columns=[f"feature_{index}" for index in range(55)],
    )
    y_train = pd.Series(
        np.where(
            X_train["feature_0"] + 0.3 * X_train["feature_1"] > 0,
            "Malware",
            "Benign",
        )
    )

    model = train_malmem_model(
        X_train,
        y_train,
        random_state=42,
    )

    X_sample = X_train.head(10)

    shap_values = explain_malmem_model(
        model,
        X_sample,
    )

    explanations = generate_malmem_explanations(
        model,
        X_sample,
        shap_values,
        top_n=5,
    )

    assert explanations.shape[0] == 10
    assert "prediction" in explanations.columns
    assert "top_features" in explanations.columns

    for features in explanations["top_features"]:
        assert len(features) == 5
