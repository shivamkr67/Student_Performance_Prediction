"""Train, tune, evaluate, and persist the best student performance model."""

from __future__ import annotations

import argparse
import logging
import pickle
from datetime import datetime, timezone

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from .config import (
    CV_FOLDS,
    DEFAULT_COURSE,
    MODEL_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
    VISUALIZATIONS_DIR,
    ensure_project_dirs,
)
from .eda import generate_eda_visualizations, write_insights_markdown
from .evaluate import (
    calculate_regression_metrics,
    extract_feature_importance,
    save_actual_vs_predicted_plot,
    save_feature_importance_plot,
    save_json,
    save_model_comparison_plot,
)
from .feature_engineering import prepare_modeling_frame
from .preprocessing import (
    build_feature_defaults,
    build_preprocessor,
    clean_student_data,
    load_student_data,
    save_processed_data,
    split_features_target,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _estimate_selector_k(X: pd.DataFrame) -> int:
    """Estimate a safe SelectKBest value after preprocessing expands features."""
    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    return min(25, transformed.shape[1])


def _model_search_spaces() -> dict[str, tuple[object, dict[str, list[object]]]]:
    """Define estimators and GridSearchCV hyperparameter spaces."""
    return {
        "Linear Regression": (
            LinearRegression(),
            {
                "model__fit_intercept": [True, False],
            },
        ),
        "Decision Tree Regressor": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                "model__max_depth": [None, 5, 10, 15],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
        "Random Forest Regressor": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
            },
        ),
        "Gradient Boosting Regressor": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [2, 3],
                "model__min_samples_split": [2, 5],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    }


def train_models(course: str = DEFAULT_COURSE, cv_folds: int = CV_FOLDS) -> dict[str, object]:
    """Run the full ML workflow and save the best model artifact."""
    ensure_project_dirs()

    logger.info("Loading UCI Student Performance dataset")
    raw_df = load_student_data(course=course)

    logger.info("Cleaning data")
    clean_df = clean_student_data(raw_df)

    logger.info("Engineering features")
    modeling_df = prepare_modeling_frame(clean_df)
    processed_path = PROCESSED_DATA_DIR / "student_modeling.csv"
    save_processed_data(modeling_df, processed_path)

    logger.info("Generating EDA visualizations")
    insights = generate_eda_visualizations(raw_df, modeling_df, VISUALIZATIONS_DIR)
    write_insights_markdown(insights, REPORTS_DIR / "eda_insights.md")

    X, y = split_features_target(modeling_df)
    selector_k = _estimate_selector_k(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    results: list[dict[str, object]] = []
    trained_models: dict[str, object] = {}
    best_params: dict[str, dict[str, object]] = {}

    logger.info("Training and tuning candidate models with GridSearchCV")
    for model_name, (estimator, param_grid) in _model_search_spaces().items():
        logger.info("Tuning %s", model_name)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("selector", SelectKBest(score_func=f_regression, k=selector_k)),
                ("model", estimator),
            ]
        )

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="r2",
            cv=cv_folds,
            n_jobs=-1,
            return_train_score=True,
        )
        grid_search.fit(X_train, y_train)

        best_pipeline = grid_search.best_estimator_
        y_pred = best_pipeline.predict(X_test)
        metrics = calculate_regression_metrics(y_test, y_pred)

        result_row = {
            "Model": model_name,
            "Best CV R2": float(grid_search.best_score_),
            "R2": metrics["R2"],
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
        }
        results.append(result_row)
        trained_models[model_name] = best_pipeline
        best_params[model_name] = grid_search.best_params_

    results_df = pd.DataFrame(results).sort_values(
        by=["R2", "RMSE"],
        ascending=[False, True],
    )
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    save_json(best_params, REPORTS_DIR / "best_params.json")
    save_model_comparison_plot(results_df, VISUALIZATIONS_DIR / "model_comparison_bar_chart.png")

    best_model_name = str(results_df.iloc[0]["Model"])
    best_model = trained_models[best_model_name]
    best_predictions = best_model.predict(X_test)
    best_metrics = calculate_regression_metrics(y_test, best_predictions)

    save_actual_vs_predicted_plot(
        y_test,
        best_predictions,
        VISUALIZATIONS_DIR / "actual_vs_predicted.png",
    )

    importance_df = extract_feature_importance(best_model)
    importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    save_feature_importance_plot(
        importance_df,
        VISUALIZATIONS_DIR / "feature_importance_plot.png",
    )

    artifact = {
        "model": best_model,
        "best_model_name": best_model_name,
        "metrics": best_metrics,
        "model_comparison": results_df.to_dict(orient="records"),
        "best_params": best_params,
        "feature_columns": X.columns.tolist(),
        "feature_defaults": build_feature_defaults(X),
        "target_column": TARGET_COLUMN,
        "course": course,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(artifact, file)

    logger.info("Best model: %s", best_model_name)
    logger.info("Best metrics: %s", best_metrics)
    logger.info("Saved model artifact to %s", MODEL_PATH)

    return artifact


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train Student Performance Prediction models.")
    parser.add_argument("--course", choices=["por", "mat"], default=DEFAULT_COURSE)
    parser.add_argument("--cv", type=int, default=CV_FOLDS, help="Cross-validation folds.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_models(course=args.course, cv_folds=args.cv)
