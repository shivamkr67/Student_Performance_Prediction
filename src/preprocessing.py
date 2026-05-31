"""Data loading, cleaning, preprocessing, and feature defaults."""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import (
    BINARY_COLUMNS,
    COURSE_FILES,
    DATASET_URL,
    NOMINAL_COLUMNS,
    RAW_DATA_DIR,
    RAW_TARGET_COLUMN,
    TARGET_COLUMN,
    ensure_project_dirs,
)

logger = logging.getLogger(__name__)


def download_dataset(force: bool = False) -> None:
    """Download and extract the UCI Student Performance dataset."""
    ensure_project_dirs()
    expected_files = [RAW_DATA_DIR / filename for filename in COURSE_FILES.values()]

    if not force and all(path.exists() for path in expected_files):
        logger.info("Dataset already exists in %s", RAW_DATA_DIR)
        return

    zip_path = RAW_DATA_DIR / "student.zip"
    try:
        logger.info("Downloading dataset from %s", DATASET_URL)
        urllib.request.urlretrieve(DATASET_URL, zip_path)

        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(RAW_DATA_DIR)

        logger.info("Dataset extracted to %s", RAW_DATA_DIR)
    except Exception as exc:
        raise RuntimeError(f"Unable to download or extract dataset: {exc}") from exc


def load_student_data(course: str = "por", force_download: bool = False) -> pd.DataFrame:
    """Load the UCI student dataset using pandas."""
    if course not in COURSE_FILES:
        valid = ", ".join(sorted(COURSE_FILES))
        raise ValueError(f"Invalid course '{course}'. Choose one of: {valid}")

    download_dataset(force=force_download)
    data_path = RAW_DATA_DIR / COURSE_FILES[course]

    if not data_path.exists():
        raise FileNotFoundError(f"Expected data file not found: {data_path}")

    try:
        return pd.read_csv(data_path, sep=";")
    except Exception as exc:
        raise RuntimeError(f"Unable to read dataset at {data_path}: {exc}") from exc


def _fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with median and categorical values with mode."""
    cleaned = df.copy()
    for column in cleaned.columns:
        if cleaned[column].isna().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        else:
            mode = cleaned[column].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            cleaned[column] = cleaned[column].fillna(fill_value)

    return cleaned


def _clip_outliers_iqr(
    df: pd.DataFrame,
    exclude_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Clip numeric outliers using the IQR rule."""
    clipped = df.copy()
    excluded = set(exclude_columns or [])
    numeric_columns = [
        col for col in clipped.select_dtypes(include=[np.number]).columns if col not in excluded
    ]

    for column in numeric_columns:
        q1 = clipped[column].quantile(0.25)
        q3 = clipped[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        clipped[column] = clipped[column].clip(lower=lower, upper=upper)

    return clipped


def clean_student_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, fill missing values, and handle outliers."""
    if df.empty:
        raise ValueError("Input dataset is empty.")

    cleaned = df.drop_duplicates().copy()
    cleaned = _fill_missing_values(cleaned)
    cleaned = _clip_outliers_iqr(cleaned, exclude_columns=[RAW_TARGET_COLUMN])
    return cleaned


def split_features_target(modeling_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a modeling frame into features and target."""
    if TARGET_COLUMN not in modeling_df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' was not found.")

    X = modeling_df.drop(columns=[TARGET_COLUMN])
    y = modeling_df[TARGET_COLUMN]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a preprocessing transformer with scaling, label encoding, and OHE."""
    binary_features = [col for col in BINARY_COLUMNS if col in X.columns]
    nominal_features = [col for col in NOMINAL_COLUMNS if col in X.columns]
    categorical_features = set(binary_features + nominal_features)
    numeric_features = [col for col in X.columns if col not in categorical_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "label_encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("binary", binary_pipeline, binary_features),
            ("nominal", nominal_pipeline, nominal_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_feature_defaults(X: pd.DataFrame) -> dict[str, object]:
    """Store median/mode defaults for app-time prediction rows."""
    defaults: dict[str, object] = {}
    for column in X.columns:
        if pd.api.types.is_numeric_dtype(X[column]):
            defaults[column] = float(X[column].median())
        else:
            mode = X[column].mode(dropna=True)
            defaults[column] = str(mode.iloc[0]) if not mode.empty else "unknown"
    return defaults


def save_processed_data(modeling_df: pd.DataFrame, path: Path) -> None:
    """Persist the modeling frame as a CSV artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    modeling_df.to_csv(path, index=False)

