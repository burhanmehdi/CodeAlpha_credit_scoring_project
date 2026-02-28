"""
Train and evaluate credit scoring models (Logistic Regression & Random Forest).

Produces evaluation metrics, plots, and saves the best model to models/model.pkl.
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CI / headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

SEED = 42
TEST_SIZE = 0.2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Load the credit dataset."""
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def add_risk_index(df: pd.DataFrame) -> pd.DataFrame:
    """Create a composite risk index feature from key risk factors."""
    df = df.copy()
    df["risk_index"] = (
        df["debt_to_income_ratio"] * 0.3
        + (df["credit_utilization"] / 100) * 0.25
        + (df["late_payments"] / df["late_payments"].max()) * 0.25
        + (df["credit_inquiries"] / 5) * 0.2
    )
    return df


def prepare_data(df: pd.DataFrame):
    """Split features/target, then into train/test sets."""
    feature_cols = [c for c in df.columns if c != "default"]
    X = df[feature_cols]
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def build_pipeline(model) -> Pipeline:
    """Build a preprocessing + model pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), slice(0, None)),  # all columns are numeric
        ],
        remainder="passthrough",
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


def evaluate_model(name: str, pipeline: Pipeline,
                   X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Print classification metrics and return a summary dict."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    return {
        "name": name,
        "pipeline": pipeline,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
    }


def plot_confusion_matrices(results: list, y_test: pd.Series) -> None:
    """Plot confusion matrices for all models side by side."""
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Default", "Default"],
                    yticklabels=["No Default", "Default"])
        ax.set_title(f"{res['name']} - Confusion Matrix")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.tight_layout()
    save_path = os.path.join(BASE_DIR, "confusion_matrices.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nConfusion matrix plot saved to {save_path}")


def plot_roc_curves(results: list, y_test: pd.Series) -> None:
    """Plot ROC curves for all models."""
    plt.figure(figsize=(8, 6))
    for res in results:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        plt.plot(fpr, tpr, label=f"{res['name']} (AUC = {res['roc_auc']:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    save_path = os.path.join(BASE_DIR, "roc_curves.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve plot saved to {save_path}")


def save_best_model(results: list) -> None:
    """Select the model with the highest ROC-AUC and persist it."""
    best = max(results, key=lambda r: r["roc_auc"])
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best["pipeline"], MODEL_PATH)
    print(f"\nBest model: {best['name']} (ROC-AUC = {best['roc_auc']:.4f})")
    print(f"Model saved to {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Load & engineer features
    df = load_data(DATA_PATH)
    df = add_risk_index(df)

    # Prepare train/test split
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1
        ),
    }

    # Train & evaluate
    results = []
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        res = evaluate_model(name, pipe, X_test, y_test)
        results.append(res)

    # Plots
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)

    # Save best model
    save_best_model(results)


if __name__ == "__main__":
    main()
