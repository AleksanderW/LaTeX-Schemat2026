import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.15,
})
sns.set_theme(style="whitegrid")
COLORS = ["#264653", "#2A9D8F", "#E9C46A", "#E76F51", "#6A4C93", "#1982C4", "#8AC926"]

SEED = 42
TUTAJ = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(TUTAJ, "..", "obrazki"))
os.makedirs(OUT, exist_ok=True)

iris = load_iris()
X, y = iris.data, iris.target
nazwy = iris.target_names
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

MODELE = {
    "SVM (RBF)": Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", random_state=SEED))]),
    "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "kNN (k=5)": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
    "Decision Tree (depth 3)": Pipeline([("scaler", StandardScaler()), ("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))]),
    "Naive Bayes": Pipeline([("scaler", StandardScaler()), ("model", GaussianNB())]),
    "Random Forest": Pipeline([("scaler", StandardScaler()), ("model", RandomForestClassifier(n_estimators=100, random_state=SEED))]),
    "Gradient Boosting": Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingClassifier(random_state=SEED))]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
print("Predykcje out-of-fold (cross_val_predict, 5-fold, seed=42):")
predykcje_cv = {}
for nazwa, m in MODELE.items():
    predykcje_cv[nazwa] = cross_val_predict(m, X_train, y_train, cv=cv)
    print(f"  {nazwa}: CV accuracy = {(predykcje_cv[nazwa] == y_train).mean():.4f}")

cm = confusion_matrix(y_train, predykcje_cv["Logistic Regression"])
fig, ax = plt.subplots(figsize=(4.2, 3.6))
sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
            xticklabels=nazwy, yticklabels=nazwy,
            linewidths=1.5, linecolor="white",
            annot_kws={"size": 10, "weight": "bold"},
            cbar_kws={"shrink": 0.75})
ax.set_xlabel("Przewidziano")
ax.set_ylabel("Prawdziwa klasa")
ax.set_title("Macierz pomylek - Logistic Regression (CV)")
fig.savefig(os.path.join(OUT, "fig_confusion.pdf"))
fig.savefig(os.path.join(OUT, "fig_confusion.png"))
plt.close(fig)
print("  -> fig_confusion")

fig, ax = plt.subplots(figsize=(7.2, 3.6))
metryki = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
etykiety = ["Accuracy", "Precision", "Recall", "F1"]
x = np.arange(len(metryki))
szer = 0.8 / len(MODELE)
for i, (nazwa, m) in enumerate(MODELE.items()):
    srednie, stdy = [], []
    for met in metryki:
        sc = cross_val_score(m, X_train, y_train, cv=cv, scoring=met)
        srednie.append(sc.mean())
        stdy.append(sc.std())
    bars = ax.bar(x + (i - len(MODELE) / 2 + 0.5) * szer, srednie, szer, yerr=stdy,
                  label=nazwa, color=COLORS[i % len(COLORS)], edgecolor="white",
                  capsize=3, error_kw={"elinewidth": 0.8, "alpha": 0.6})
    for b, v in zip(bars, srednie):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="#333")
ax.set_xticks(x)
ax.set_xticklabels(etykiety)
ax.set_ylim(0.8, 1.0)
ax.set_ylabel("Wartosc metryki")
ax.set_title("Porownanie 7 modeli: srednia 5-fold CV ± odch. std")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.savefig(os.path.join(OUT, "fig_porownanie.pdf"))
fig.savefig(os.path.join(OUT, "fig_porownanie.png"))
plt.close(fig)
print("  -> fig_porownanie")

df = pd.DataFrame(X, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
df["species"] = [nazwy[t] for t in y]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=False)
sns.scatterplot(data=df, x="petal_length", y="petal_width", hue="species", palette=COLORS[:3], s=45, ax=axes[0])
axes[0].set_title("Platka: dlugosc vs szerokosc")
axes[0].set_xlabel("petal length [cm]")
axes[0].set_ylabel("petal width [cm]")
sns.boxplot(data=df, x="species", y="petal_length", hue="species", palette=COLORS[:3], legend=False, ax=axes[1])
axes[1].set_title("Rozklad dl. platka per gatunek")
axes[1].set_xlabel("")
fig.savefig(os.path.join(OUT, "fig_cechy.pdf"))
fig.savefig(os.path.join(OUT, "fig_cechy.png"))
plt.close(fig)
print("  -> fig_cechy")

g = sns.pairplot(df, hue="species", palette=COLORS[:3], diag_kind="hist", plot_kws={"s": 18})
g.fig.suptitle("Iris: wszystkie pary cech (pairplot)", y=1.01, fontweight="bold")
g.savefig(os.path.join(OUT, "fig_pairplot.pdf"))
g.savefig(os.path.join(OUT, "fig_pairplot.png"))
plt.close("all")
print("  -> fig_pairplot")
print(f"\nZapisano wykresy do: {OUT}")
