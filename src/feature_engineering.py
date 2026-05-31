"""Feature engineering utilities for the Student Performance dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DROP_AFTER_ENGINEERING


STUDY_TIME_TO_HOURS = {
    1: 1.0,   # <2 hours in the original UCI coding
    2: 3.5,   # 2 to 5 hours
    3: 7.5,   # 5 to 10 hours
    4: 12.0,  # >10 hours
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create production-friendly features from the raw UCI columns."""
    engineered = df.copy()

    if {"G1", "G2"}.issubset(engineered.columns):
        engineered["previous_score"] = ((engineered["G1"] + engineered["G2"]) / 2.0) * 5.0

    if "G3" in engineered.columns:
        engineered["final_score"] = engineered["G3"] * 5.0

    if "absences" in engineered.columns:
        # UCI does not publish total working days, so this converts absences into
        # a stable 0-100 attendance proxy using the observed dataset range.
        absence_reference = max(float(engineered["absences"].max()), 1.0)
        engineered["attendance_percent"] = 100.0 - (
            engineered["absences"].clip(lower=0) / absence_reference * 100.0
        )
        engineered["attendance_percent"] = engineered["attendance_percent"].clip(0, 100)

    if "studytime" in engineered.columns:
        engineered["study_hours_per_week"] = (
            engineered["studytime"].map(STUDY_TIME_TO_HOURS).fillna(3.5)
        )

    if {"Medu", "Fedu"}.issubset(engineered.columns):
        engineered["parental_education_avg"] = (
            engineered["Medu"] + engineered["Fedu"]
        ) / 2.0

    support_columns = [col for col in ["schoolsup", "famsup", "paid"] if col in engineered.columns]
    if support_columns:
        engineered["academic_support_count"] = (
            engineered[support_columns].eq("yes").sum(axis=1)
        )

    lifestyle_columns = [col for col in ["Dalc", "Walc", "goout"] if col in engineered.columns]
    if lifestyle_columns:
        engineered["lifestyle_risk_score"] = engineered[lifestyle_columns].mean(axis=1)

    if {"internet", "higher"}.issubset(engineered.columns):
        engineered["learning_resource_score"] = (
            engineered[["internet", "higher"]].eq("yes").sum(axis=1)
        )

    return engineered


def prepare_modeling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a modeling-ready frame with engineered columns and no leakage fields."""
    modeling_df = engineer_features(df)
    drop_columns = [col for col in DROP_AFTER_ENGINEERING if col in modeling_df.columns]
    modeling_df = modeling_df.drop(columns=drop_columns)
    modeling_df = modeling_df.replace([np.inf, -np.inf], np.nan)
    return modeling_df

