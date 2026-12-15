"""
CodeAlpha Machine Learning Internship - Task 1: Credit Scoring Model
Goal: predict whether an individual is creditworthy from past financial data.
Models: Logistic Regression, Decision Tree, Random Forest
Metrics: Precision, Recall, F1-Score, ROC-AUC

NOTE: A synthetic dataset is generated so the project runs anywhere with no download.
To use a real dataset (e.g. "German Credit" from UCI or "Give Me Some Credit" from Kaggle),
replace load_data() with pd.read_csv(...) and keep a binary column named "creditworthy".
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(21, 70, n),
        "income": rng.lognormal(10.8, 0.5, n).round(0),           # yearly income
        "total_debt": rng.lognormal(10.0, 0.9, n).round(0),
        "credit_utilization": rng.beta(2, 3, n).round(3),          # 0-1
        "num_credit_lines": rng.integers(1, 15, n),
        "late_payments_2y": rng.poisson(1.2, n),
        "years_credit_history": rng.integers(0, 35, n),
    })
    # Hidden "true" risk rule + noise -> label (1 = creditworthy, 0 = default risk)
    dti = df["total_debt"] / df["income"]
    score = (1.2 - 1.5 * dti - 2.0 * df["credit_utilization"]
             - 0.5 * df["late_payments_2y"] + 0.04 * df["years_credit_history"]
             + 0.00001 * (df["income"] - 50000) + rng.normal(0, 0.7, n))
    df["creditworthy"] = (score > np.median(score) - 0.3).astype(int)
    return df


def engineer_features(df):
    df = df.copy()
    df["debt_to_income"] = df["total_debt"] / df["income"]
    df["late_per_year_history"] = df["late_payments_2y"] / (df["years_credit_history"] + 1)
    df["debt_per_credit_line"] = df["total_debt"] / df["num_credit_lines"]
    return df


df = engineer_features(load_data())
print("Shape:", df.shape)
print("Class balance:\n", df["creditworthy"].value_counts(normalize=True).round(3))

X = df.drop(columns="creditworthy")
y = df["creditworthy"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

rows, fitted = [], {}
for name, m in models.items():
    m.fit(X_train, y_train)
    fitted[name] = m
    pred = m.predict(X_test)
    proba = m.predict_proba(X_test)[:, 1]
    rows.append({"Model": name,
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "ROC-AUC": roc_auc_score(y_test, proba)})

results = pd.DataFrame(rows).set_index("Model").round(4)
print("\nModel comparison:\n", results)

best_name = results["ROC-AUC"].idxmax()
best = fitted[best_name]
print(f"\nBest model (by ROC-AUC): {best_name}\n")
print(classification_report(y_test, best.predict(X_test),
                            target_names=["default risk", "creditworthy"]))

# Plots
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, cmap="Blues",
                                      display_labels=["default risk", "creditworthy"])
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots()
for name, m in fitted.items():
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
ax.set_title("ROC Curves")
plt.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()

imp = pd.Series(fitted["Random Forest"].feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", title="Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("Saved confusion_matrix.png, roc_curves.png, feature_importance.png")
