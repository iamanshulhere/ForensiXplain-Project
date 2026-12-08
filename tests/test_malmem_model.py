import numpy as np
import pandas as pd


def test_malmem_random_forest_trains_and_predicts():
    from src.models.malmem_model import train_malmem_model

    rng = np.random.default_rng(42)
    X_train = pd.DataFrame(
        rng.normal(size=(96, 55)),
        columns=[f"feature_{index}" for index in range(55)],
    )
    y_train = pd.Series(
        np.where(X_train["feature_0"] > 0, "Malware", "Benign")
    )
    X_test = X_train.iloc[:12].copy()

    model = train_malmem_model(
        X_train,
        y_train,
        random_state=42,
    )

    predictions = model.predict(X_test)

    assert predictions.shape[0] == X_test.shape[0]
    assert set(predictions).issubset({"Benign", "Malware"})
    assert len(model.feature_importances_) == 55
