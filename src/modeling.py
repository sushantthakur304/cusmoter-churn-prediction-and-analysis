"""Logistic regression model training and evaluation."""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COLUMN, MODEL_PATH, POWERBI_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COLUMN


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features from the churn target."""

    feature_df = df.drop(columns=[TARGET_COLUMN])
    if ID_COLUMN in feature_df.columns:
        feature_df = feature_df.drop(columns=[ID_COLUMN])

    target = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Churn target must contain only Yes/No values.")

    return feature_df, target.astype(int)


def build_model_pipeline(features: pd.DataFrame) -> Pipeline:
    """Build a preprocessing and logistic regression pipeline."""

    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE),
            ),
        ]
    )


def _feature_names(pipeline: Pipeline, features: pd.DataFrame) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()
    encoded_names = (
        preprocessor.named_transformers_["categorical"]
        .get_feature_names_out(categorical_features)
        .tolist()
        if categorical_features
        else []
    )
    return numeric_features + encoded_names


def save_confusion_matrix(y_test: pd.Series, predictions: pd.Series) -> None:
    matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
    )
    plt.title("Logistic Regression Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    output_path = REPORTS_DIR / "figures" / "08_confusion_matrix.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_feature_importance(pipeline: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    names = _feature_names(pipeline, features)
    coefficients = pipeline.named_steps["model"].coef_[0]
    importance = (
        pd.DataFrame({"feature": names, "coefficient": coefficients})
        .assign(abs_coefficient=lambda data: data["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
    )

    reports_path = REPORTS_DIR / "feature_importance.csv"
    powerbi_path = POWERBI_DIR / "feature_importance.csv"
    importance.to_csv(reports_path, index=False)
    importance.to_csv(powerbi_path, index=False)

    top_features = importance.head(15).sort_values("abs_coefficient", ascending=True)
    plt.figure(figsize=(9, 7))
    colors = ["#E45756" if value > 0 else "#4C78A8" for value in top_features["coefficient"]]
    plt.barh(top_features["feature"], top_features["coefficient"], color=colors)
    plt.title("Top Logistic Regression Feature Importances")
    plt.xlabel("Coefficient Impact on Churn")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "figures" / "09_feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close()

    return importance


def choose_accuracy_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose a decision threshold on training data and apply it to held-out data."""

    candidates = np.linspace(0.25, 0.75, 101)
    scores = [
        (accuracy_score(y_true, (probabilities >= threshold).astype(int)), threshold)
        for threshold in candidates
    ]
    best_score = max(score for score, _ in scores)
    best_thresholds = [threshold for score, threshold in scores if score == best_score]
    return float(min(best_thresholds, key=lambda threshold: abs(threshold - 0.5)))


def train_logistic_regression(df: pd.DataFrame) -> dict[str, float]:
    """Train, evaluate, and save the logistic regression model."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    features, target = split_features_target(df)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    pipeline = build_model_pipeline(features)
    pipeline.fit(x_train, y_train)

    train_probabilities = pipeline.predict_proba(x_train)[:, 1]
    decision_threshold = choose_accuracy_threshold(y_train, train_probabilities)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= decision_threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "decision_threshold": decision_threshold,
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
    }

    with (REPORTS_DIR / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    save_confusion_matrix(y_test, predictions)
    save_feature_importance(pipeline, features)
    joblib.dump(pipeline, MODEL_PATH)

    return metrics
