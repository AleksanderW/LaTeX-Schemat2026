import os

import joblib
import numpy as np

SPECIES = ["setosa", "versicolor", "virginica"]
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def predict(model, features) -> str:
    data = np.asarray(features, dtype=float).reshape(1, -1)
    if data.shape[1] != 4:
        raise ValueError(f"Oczekiwano 4 cech, otrzymano {data.shape[1]}")
    return SPECIES[int(model.predict(data)[0])]
