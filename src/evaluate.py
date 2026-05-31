"""Model evaluation and visualization helpers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate standard regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
    }


def save_json(data: dict, path: Path) -> None:
    """Save a dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_model_comparison_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    """Create a model comparison bar chart for R2 and RMSE."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = results_df.melt(
        id_vars="Model",
        value_vars=["R2", "RMSE"],
        var_name="Metric",
        value_name="Value",
    )

    plt.figure(figsize=(11, 6))
    sns.barplot(data=plot_df, x="Model", y="Value", hue="Metric", palette="Set2")
    plt.title("Model Comparison")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_actual_vs_predicted_plot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Create an actual vs predicted scatter plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    min_value = float(min(y_true.min(), y_pred.min()))
    max_value = float(max(y_true.max(), y_pred.max()))

    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.75, color="#2563eb", edgecolor="white")
    plt.plot([min_value, max_value], [min_value, max_value], color="#ef4444", linewidth=2)
    plt.xlabel("Actual Score")
    plt.ylabel("Predicted Score")
    plt.title("Actual vs Predicted Student Scores")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def get_selected_feature_names(model_pipeline) -> list[str]:
    """Return feature names after preprocessing and SelectKBest."""
    preprocessor = model_pipeline.named_steps["preprocessor"]
    selector = model_pipeline.named_steps["selector"]

    feature_names = np.array(preprocessor.get_feature_names_out())
    support_mask = selector.get_support()
    return feature_names[support_mask].tolist()


def extract_feature_importance(model_pipeline) -> pd.DataFrame:
    """Extract feature importance or absolute coefficients from the best model."""
    feature_names = get_selected_feature_names(model_pipeline)
    estimator = model_pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        importance_type = "importance"
    elif hasattr(estimator, "coef_"):
        importance = np.abs(np.ravel(estimator.coef_))
        importance_type = "absolute_coefficient"
    else:
        return pd.DataFrame(columns=["feature", "importance", "importance_type"])

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
            "importance_type": importance_type,
        }
    )
    return importance_df.sort_values("importance", ascending=False)


def save_feature_importance_plot(importance_df: pd.DataFrame, output_path: Path, top_n: int = 15) -> None:
    """Create a horizontal feature importance plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if importance_df.empty:
        plt.figure(figsize=(9, 5))
        plt.text(0.5, 0.5, "Feature importance unavailable", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=180)
        plt.close()
        return

    top_features = importance_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=top_features,
        x="importance",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
    )
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Top Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
