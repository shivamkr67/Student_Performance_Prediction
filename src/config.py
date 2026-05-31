"""Central configuration for paths, dataset metadata, and model settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
VISUALIZATIONS_DIR = REPORTS_DIR / "visualizations"

DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
DATASET_PAGE_URL = "https://uci-ics-mlr-prod.aws.uci.edu/dataset/320/student+performance"
DEFAULT_COURSE = "por"
COURSE_FILES = {
    "mat": "student-mat.csv",
    "por": "student-por.csv",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET_COLUMN = "final_score"
RAW_TARGET_COLUMN = "G3"
MODEL_PATH = MODELS_DIR / "model.pkl"

BINARY_COLUMNS = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]

NOMINAL_COLUMNS = ["Mjob", "Fjob", "reason", "guardian"]

DROP_AFTER_ENGINEERING = [
    "G1",
    "G2",
    "G3",
    "absences",
    "studytime",
    "Medu",
    "Fedu",
]


def ensure_project_dirs() -> None:
    """Create required project directories if they do not exist."""
    for directory in [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        NOTEBOOKS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        VISUALIZATIONS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

