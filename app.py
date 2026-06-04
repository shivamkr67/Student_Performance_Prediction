"""Streamlit app for real-time student performance prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import MODEL_PATH, REPORTS_DIR, VISUALIZATIONS_DIR
from src.predict import (
    PARENT_EDUCATION_LEVELS,
    create_student_input,
    load_model,
    predict_student_score,
)
from src.train import train_models


st.set_page_config(
    page_title="Student Performance Prediction System",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_artifact():
    """Cache the trained model artifact, rebuilding stale pickle files when needed."""
    try:
        return load_model(MODEL_PATH), None
    except Exception as exc:
        if not _should_retrain_model(exc):
            raise

        artifact = train_models()
        return artifact, (
            "The saved model artifact was incompatible with this deployment "
            "environment, so the app rebuilt it automatically."
        )


def _should_retrain_model(exc: Exception) -> bool:
    """Detect deployment-safe cases where retraining is better than crashing."""
    message = str(exc).lower()
    retrain_markers = (
        "model file not found",
        "numpy._core",
        "no module named",
        "pickle",
        "incompatible",
        "scikit-learn",
        "sklearn",
    )
    retrainable_types = (
        FileNotFoundError,
        ModuleNotFoundError,
        ImportError,
        AttributeError,
        EOFError,
        ValueError,
    )
    return isinstance(exc, retrainable_types) or any(marker in message for marker in retrain_markers)


def show_training_outputs() -> None:
    """Display model reports and plots when available."""
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    feature_plot = VISUALIZATIONS_DIR / "feature_importance_plot.png"
    comparison_plot = VISUALIZATIONS_DIR / "model_comparison_bar_chart.png"
    actual_plot = VISUALIZATIONS_DIR / "actual_vs_predicted.png"

    if comparison_path.exists():
        st.subheader("Model Comparison")
        comparison_df = pd.read_csv(comparison_path)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    col_a, col_b, col_c = st.columns(3)
    if feature_plot.exists():
        col_a.image(str(feature_plot), caption="Feature Importance", use_container_width=True)
    if comparison_plot.exists():
        col_b.image(str(comparison_plot), caption="Model Comparison", use_container_width=True)
    if actual_plot.exists():
        col_c.image(str(actual_plot), caption="Actual vs Predicted", use_container_width=True)


def main() -> None:
    st.title("Student Performance Prediction System")
    st.caption("Real-time ML inference using attendance, study habits, previous scores, and learning context.")

    try:
        with st.spinner("Preparing model artifact..."):
            artifact, artifact_status = get_artifact()
    except Exception as exc:
        st.error(str(exc))
        st.code("python -m src.train", language="bash")
        st.stop()

    if artifact_status:
        st.info(artifact_status)

    input_col, result_col = st.columns([0.9, 1.1])

    with input_col:
        st.subheader("Student Inputs")
        with st.form("prediction_form"):
            attendance = st.slider("Attendance (%)", 0, 100, 85)
            study_hours = st.slider("Study Hours per Week", 0.0, 40.0, 7.5, 0.5)
            previous_score = st.slider("Previous Score (%)", 0, 100, 70)
            parental_education = st.selectbox(
                "Parental Education",
                list(PARENT_EDUCATION_LEVELS.keys()),
                index=3,
            )
            internet_access = st.radio("Internet Access", ["yes", "no"], horizontal=True)
            extracurricular = st.radio("Extracurricular Activities", ["yes", "no"], horizontal=True)
            predict_button = st.form_submit_button(
                "Predict Score",
                type="primary",
                use_container_width=True,
            )

    with result_col:
        st.subheader("Prediction")
        if predict_button:
            input_df = create_student_input(
                artifact=artifact,
                attendance=attendance,
                study_hours=study_hours,
                previous_score=previous_score,
                parental_education=parental_education,
                internet_access=internet_access,
                extracurricular_activities=extracurricular,
            )
            result = predict_student_score(input_df, artifact)
            confidence = result["confidence"]

            score_col, category_col, confidence_col = st.columns(3)
            score_col.metric("Predicted Score", f"{result['predicted_score']:.2f}/100")
            category_col.metric("Performance Category", result["performance_category"])
            confidence_col.metric("Confidence", f"{confidence['label']} ({confidence['score']}%)")
            st.caption(f"Estimated 95% error margin: +/- {confidence['error_margin']} score points")
            st.progress(int(result["predicted_score"]))
        else:
            st.info("Enter the student details and click Predict Score.")

    st.divider()

    st.subheader("Best Model")
    metrics = artifact.get("metrics", {})
    st.write(f"Selected model: **{artifact.get('best_model_name', 'Unavailable')}**")
    metric_cols = st.columns(4)
    metric_cols[0].metric("R2", f"{metrics.get('R2', 0):.3f}")
    metric_cols[1].metric("MAE", f"{metrics.get('MAE', 0):.2f}")
    metric_cols[2].metric("MSE", f"{metrics.get('MSE', 0):.2f}")
    metric_cols[3].metric("RMSE", f"{metrics.get('RMSE', 0):.2f}")

    st.divider()
    show_training_outputs()


if __name__ == "__main__":
    main()
