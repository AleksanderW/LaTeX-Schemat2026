import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42

MODELE = {
    "logistic_regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "kNN_k5": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
    "decision_tree": Pipeline([("scaler", StandardScaler()), ("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))]),
    "svm_rbf": Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", random_state=SEED))]),
    "random_forest": Pipeline([("scaler", StandardScaler()), ("model", RandomForestClassifier(n_estimators=100, random_state=SEED))]),
    "gradient_boosting": Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingClassifier(random_state=SEED))]),
    "naive_bayes": Pipeline([("scaler", StandardScaler()), ("model", GaussianNB())]),
}

METRICS = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
MODEL_DOCELOWY = "logistic_regression"


def load_data():
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def evaluate_cv(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    wyniki = {}
    for nazwa, model in MODELE.items():
        start = time.perf_counter()
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=METRICS, n_jobs=-1)
        czas = time.perf_counter() - start
        wyniki[nazwa] = {m: {"mean": float(np.mean(scores[f"test_{m}"])), "std": float(np.std(scores[f"test_{m}"]))} for m in METRICS}
        wyniki[nazwa]["czas_treningu_s"] = round(czas, 3)
        print(f"  {nazwa}: " + "  ".join(f"{m.split('_')[0]}={wyniki[nazwa][m]['mean']:.3f}±{wyniki[nazwa][m]['std']:.3f}" for m in METRICS))
    return wyniki


def pick_best(wyniki_cv):
    return max(wyniki_cv, key=lambda n: wyniki_cv[n]["f1_weighted"]["mean"])


def main():
    print("=== 1. Dane: Iris, podzial 80/20 (stratify=y, random_state=42) ===")
    X_train, X_test, y_train, y_test = load_data()
    print(f"    trening: {X_train.shape}, test: {X_test.shape}")
    print("\n=== 2. Walidacja krzyzowa (5-fold StratifiedKFold, seed=42) ===")
    wyniki_cv = evaluate_cv(X_train, y_train)
    najlepszy = pick_best(wyniki_cv)
    print(f"\n=== 3. Najlepszy model wg f1_weighted: {najlepszy} ===")
    print(f"    Do aplikacji trafia: {MODEL_DOCELOWY}")
    model = MODELE[MODEL_DOCELOWY]
    model.fit(X_train, y_train)
    print(f"    Dokladnosc na zbiorze testowym: {model.score(X_test, y_test):.4f}")
    joblib.dump(model, "model.pkl")
    print("    Zapisano model.pkl")
    raport = {
        "seed": SEED,
        "data": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "najlepszy_model": najlepszy,
        "model_aplikacji": MODEL_DOCELOWY,
        "cv_wyniki": wyniki_cv,
        "test_accuracy": float(model.score(X_test, y_test)),
    }
    with open("raport.json", "w", encoding="utf-8") as f:
        json.dump(raport, f, indent=2, ensure_ascii=False)
    print("    Zapisano raport.json (metryki CV + test)")


if __name__ == "__main__":
    main()
