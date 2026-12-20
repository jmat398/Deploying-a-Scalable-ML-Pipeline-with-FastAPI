import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)


@pytest.fixture
def sample_data():
    """Provide a small dataset for repeatable unit tests."""
    X = np.array([
        [20, 10],
        [25, 20],
        [30, 30],
        [35, 40],
        [45, 50],
        [50, 60],
        [55, 70],
        [60, 80],
    ])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


def test_process_data():
    """Verify categorical encoding and label conversion."""
    data = pd.DataFrame({
        "age": [25, 45, 35],
        "workclass": ["Private", "Federal-gov", "Private"],
        "salary": ["<=50K", ">50K", "<=50K"],
    })

    X, y, encoder, lb = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )

    assert X.shape == (3, 3)
    np.testing.assert_array_equal(y, [0, 1, 0])
    assert encoder is not None
    assert lb is not None


def test_train_and_inference(sample_data):
    """Verify that training produces valid binary predictions."""
    X, y = sample_data
    model = train_model(X, y)
    predictions = inference(model, X)

    assert isinstance(model, RandomForestClassifier)
    assert predictions.shape == y.shape
    assert set(predictions).issubset({0, 1})


def test_compute_model_metrics():
    """Verify metrics against known expected values."""
    y = np.array([0, 1, 1, 0])
    predictions = np.array([0, 1, 0, 1])

    precision, recall, f1 = compute_model_metrics(y, predictions)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_model_serialization(sample_data, tmp_path):
    """Verify that saving and loading preserves predictions."""
    X, y = sample_data
    model = train_model(X, y)

    path = tmp_path / "test_model.pkl"
    save_model(model, path)

    restored_model = load_model(path)

    assert path.exists()
    np.testing.assert_array_equal(
        inference(model, X),
        inference(restored_model, X),
    )
