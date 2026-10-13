import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_logic import SPECIES, predict, load_model
from train_model import SEED, MODELE


@pytest.fixture
def data():
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


@pytest.fixture
def trained(data):
    X_train, X_test, y_train, y_test = data
    model = MODELE["logistic_regression"]
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def test_predict_setosa(trained):
    model, *_ = trained
    assert predict(model, [5.1, 3.5, 1.4, 0.2]) == "setosa"


def test_predict_returns_valid_species(trained):
    model, *_ = trained
    assert predict(model, [6.7, 3.0, 5.2, 2.3]) in SPECIES


def test_predict_rejects_wrong_feature_count(trained):
    model, *_ = trained
    with pytest.raises(ValueError, match="4 cech"):
        predict(model, [5.1, 3.5, 1.4])


def test_predict_accepts_numpy(trained):
    model, *_ = trained
    assert predict(model, np.array([5.1, 3.5, 1.4, 0.2])) == "setosa"


def test_model_good_test_accuracy(trained):
    model, X_train, X_test, y_train, y_test = trained
    assert model.score(X_test, y_test) >= 0.90


def test_model_good_train_accuracy(trained):
    model, X_train, X_test, y_train, y_test = trained
    assert model.score(X_train, y_train) >= 0.90


def test_stratified_folds_keep_ratios(data):
    X_train, X_test, y_train, y_test = data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for _, idx_test in cv.split(X_train, y_train):
        _, counts = np.unique(y_train[idx_test], return_counts=True)
        assert len(counts) == 3
        assert counts.min() == counts.max()


def test_results_reproducible(data):
    X_train, X_test, y_train, y_test = data
    m1 = MODELE["kNN_k5"]
    m1.fit(X_train, y_train)
    m2 = MODELE["kNN_k5"]
    m2.fit(X_train, y_train)
    assert np.array_equal(m1.predict(X_test), m2.predict(X_test))


def test_pipeline_has_scaler_and_model(trained):
    model, *_ = trained
    assert isinstance(model, Pipeline)
    kroki = dict(model.named_steps)
    assert "scaler" in kroki and "model" in kroki
    assert isinstance(kroki["scaler"], StandardScaler)


def test_loaded_model_file():
    assert predict(load_model(), [5.1, 3.5, 1.4, 0.2]) == "setosa"
