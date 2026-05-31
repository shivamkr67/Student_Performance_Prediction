"""Prediction helpers for batch and Streamlit inference."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from .config import MODEL_PATH


PARENT_EDUCATION_LEVELS = {
    "None": 0.0,
    "Primary education": 1.0,
    "Middle school": 2.0,
    "High school": 3.0,
    "Higher education": 4.0,
}


def load_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load the serialized model artifact."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python -m src.train` first."
        )

    with model_path.open("rb") as file:
        artifact = pickle.load(file)

    required_keys = {"model", "feature_columns", "feature_defaults", "metrics"}
    missing_keys = required_keys.difference(artifact)
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise KeyError(f"Model artifact is missing required keys: {missing}")

    return artifact


def _yes_no(value: str | bool) -> str:
    """Normalize UI values into the dataset's yes/no format."""
    if isinstance(value, bool):
        return "yes" if value else "no"

    normalized = str(value).strip().lower()
    return "yes" if normalized in {"yes", "y", "true", "1", "available"} else "no"


def create_student_input(
    artifact: dict[str, Any],
    attendance: float,
    study_hours: float,
    previous_score: float,
    parental_education: str | float,
    internet_access: str | bool,
    extracurricular_activities: str | bool,
) -> pd.DataFrame:
    """Create a model-ready one-row dataframe from app/user inputs."""
    defaults = artifact["feature_defaults"].copy()

    if isinstance(parental_education, str):
        parent_value = PARENT_EDUCATION_LEVELS.get(parental_education, 2.0)
    else:
        parent_value = float(parental_education)

    defaults.update(
        {
            "attendance_percent": float(attendance),
            "study_hours_per_week": float(study_hours),
            "previous_score": float(previous_score),
            "parental_education_avg": parent_value,
            "internet": _yes_no(internet_access),
            "activities": _yes_no(extracurricular_activities),
        }
    )

    return pd.DataFrame([defaults], columns=artifact["feature_columns"])


def performance_category(score: float) -> str:
    """Convert a predicted score into an academic performance category."""
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Needs Improvement"


def confidence_indicator(artifact: dict[str, Any]) -> dict[str, float | str]:
    """Estimate confidence from the best model's test RMSE."""
    rmse = float(artifact.get("metrics", {}).get("RMSE", 10.0))
    confidence_score = max(0.0, min(100.0, 100.0 - (rmse * 3.0)))

    if confidence_score >= 85:
        label = "High"
    elif confidence_score >= 70:
        label = "Medium"
    else:
        label = "Low"

    return {
        "label": label,
        "score": round(confidence_score, 1),
        "error_margin": round(1.96 * rmse, 2),
    }


def predict_student_score(input_df: pd.DataFrame, artifact: dict[str, Any]) -> dict[str, Any]:
    """Predict student score and return user-facing metadata."""
    model = artifact["model"]
    raw_prediction = float(model.predict(input_df)[0])
    predicted_score = round(max(0.0, min(100.0, raw_prediction)), 2)

    return {
        "predicted_score": predicted_score,
        "performance_category": performance_category(predicted_score),
        "confidence": confidence_indicator(artifact),
    }

