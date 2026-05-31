"""Exploratory data analysis visualizations and insights."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import TARGET_COLUMN


def save_missing_values_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Visualize missing values by column."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]

    plt.figure(figsize=(10, 5))
    if missing.empty:
        plt.text(0.5, 0.5, "No missing values found", ha="center", va="center", fontsize=14)
        plt.axis("off")
    else:
        sns.barplot(x=missing.values, y=missing.index, palette="crest")
        plt.xlabel("Missing Values")
        plt.ylabel("Column")
        plt.title("Missing Values Analysis")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_score_distribution(modeling_df: pd.DataFrame, output_path: Path) -> None:
    """Plot the distribution of final student scores."""
    plt.figure(figsize=(9, 5))
    sns.histplot(modeling_df[TARGET_COLUMN], kde=True, bins=20, color="#14b8a6")
    plt.xlabel("Final Score")
    plt.ylabel("Student Count")
    plt.title("Distribution of Student Scores")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_correlation_heatmap(modeling_df: pd.DataFrame, output_path: Path) -> None:
    """Create a correlation heatmap for numeric features."""
    numeric_df = modeling_df.select_dtypes(include="number")
    corr = numeric_df.corr(numeric_only=True)

    plt.figure(figsize=(13, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.4, annot=False)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_pairplot_analysis(modeling_df: pd.DataFrame, output_path: Path) -> None:
    """Create a pairplot for the most interpretable engineered features."""
    preferred_columns = [
        TARGET_COLUMN,
        "previous_score",
        "attendance_percent",
        "study_hours_per_week",
        "parental_education_avg",
        "failures",
    ]
    columns = [col for col in preferred_columns if col in modeling_df.columns]

    pairplot_df = modeling_df[columns].dropna()
    grid = sns.pairplot(pairplot_df, corner=True, diag_kind="hist")
    grid.fig.suptitle("Pairplot Analysis", y=1.02)
    grid.fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(grid.fig)


def generate_eda_visualizations(
    raw_df: pd.DataFrame,
    modeling_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, object]:
    """Generate EDA plots and return summary insights."""
    output_dir.mkdir(parents=True, exist_ok=True)

    save_missing_values_plot(raw_df, output_dir / "missing_values_analysis.png")
    save_score_distribution(modeling_df, output_dir / "score_distribution.png")
    save_correlation_heatmap(modeling_df, output_dir / "correlation_heatmap.png")
    save_pairplot_analysis(modeling_df, output_dir / "pairplot_analysis.png")

    numeric_corr = modeling_df.select_dtypes(include="number").corr(numeric_only=True)
    target_corr = (
        numeric_corr[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN], errors="ignore")
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .head(8)
    )

    insights = {
        "rows": int(modeling_df.shape[0]),
        "columns": int(modeling_df.shape[1]),
        "target_mean": float(modeling_df[TARGET_COLUMN].mean()),
        "target_min": float(modeling_df[TARGET_COLUMN].min()),
        "target_max": float(modeling_df[TARGET_COLUMN].max()),
        "top_numeric_correlations": {
            key: float(value) for key, value in target_corr.to_dict().items()
        },
    }
    return insights


def write_insights_markdown(insights: dict[str, object], output_path: Path) -> None:
    """Write EDA insights to a Markdown report."""
    lines = [
        "# EDA Insights",
        "",
        f"- Rows analyzed: {insights['rows']}",
        f"- Columns after engineering: {insights['columns']}",
        f"- Average final score: {insights['target_mean']:.2f}",
        f"- Score range: {insights['target_min']:.2f} to {insights['target_max']:.2f}",
        "",
        "## Strongest numeric correlations with final score",
    ]

    correlations = insights.get("top_numeric_correlations", {})
    if correlations:
        lines.extend([f"- {feature}: {value:.3f}" for feature, value in correlations.items()])
    else:
        lines.append("- No numeric correlations available.")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

