# Student Performance Prediction System

Production-ready machine learning project that predicts a student's final academic score using attendance, study hours, previous grades, parental education, internet access, extracurricular activities, and other education-related factors.

The project is designed for AI/ML internship portfolios, placement submissions, and entry-level Machine Learning Engineer resumes.

## Project Overview

This system uses the public UCI Student Performance dataset to build, compare, tune, and deploy regression models for academic performance prediction. It includes an end-to-end ML workflow:

- Data ingestion with pandas
- Missing value handling, duplicate removal, and outlier treatment
- EDA and visualization with Matplotlib and Seaborn
- Feature engineering for production-friendly app inputs
- Label encoding, one-hot encoding, and StandardScaler preprocessing
- Feature selection with SelectKBest
- Model comparison across four regression algorithms
- Hyperparameter tuning with GridSearchCV and cross-validation
- Streamlit app for real-time predictions

## Problem Statement

Educational institutions often need early signals of student performance risk. This project predicts a student's final score from academic history, learning behavior, family background, and access-related factors. The goal is to support data-driven academic guidance and intervention planning.

## Dataset Description

Dataset: [UCI Student Performance Dataset](https://uci-ics-mlr-prod.aws.uci.edu/dataset/320/student+performance)

Direct source used by the training pipeline:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip
```

The project defaults to the Portuguese course dataset (`student-por.csv`) because it has more student records than the math dataset. You can train on the math dataset with `--course mat`.

Key raw features include:

- `G1`, `G2`, `G3`: first, second, and final period grades
- `absences`: school absences
- `studytime`: weekly study time category
- `Medu`, `Fedu`: parental education levels
- `internet`: internet access at home
- `activities`: extracurricular activities
- `schoolsup`, `famsup`, `paid`: support-related variables
- `health`, `goout`, `failures`, and other student context features

Engineered production features include:

- `previous_score`
- `attendance_percent`
- `study_hours_per_week`
- `parental_education_avg`
- `academic_support_count`
- `lifestyle_risk_score`
- `learning_resource_score`

Target variable:

- `final_score`: transformed from `G3` to a 0-100 scale

## Project Structure

```text
Student_Performance_Prediction/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   `-- Student_Performance_EDA.ipynb
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- preprocessing.py
|   |-- feature_engineering.py
|   |-- eda.py
|   |-- train.py
|   |-- evaluate.py
|   `-- predict.py
|-- models/
|   `-- model.pkl
|-- reports/
|   |-- best_params.json
|   |-- eda_insights.md
|   |-- feature_importance.csv
|   |-- model_comparison.csv
|   `-- visualizations/
|-- app.py
|-- requirements.txt
`-- README.md
```

## System Architecture

```mermaid
flowchart LR
    A["UCI Student Dataset"] --> B["Data Cleaning"]
    B --> C["Feature Engineering"]
    C --> D["Preprocessing Pipeline"]
    D --> E["Feature Selection"]
    E --> F["Model Training + GridSearchCV"]
    F --> G["Best Model Selection"]
    G --> H["Pickle Model Artifact"]
    H --> I["Streamlit Prediction App"]
```

## Model Development Process

1. Load the UCI Student Performance dataset with pandas.
2. Remove duplicate records.
3. Fill missing numeric values with medians and categorical values with modes.
4. Clip numeric outliers using the IQR rule.
5. Create engineered features for attendance, study hours, previous score, parent education, academic support, lifestyle risk, and learning resources.
6. Split data into train and test sets.
7. Apply preprocessing:
   - StandardScaler for numeric features
   - OrdinalEncoder for binary categorical features, used as label encoding
   - OneHotEncoder for nominal categorical features
8. Apply SelectKBest feature selection.
9. Train and compare multiple regressors.
10. Save the best model and reports.

## Machine Learning Models

The project trains and compares:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

## Hyperparameter Tuning

GridSearchCV with cross-validation is used to tune:

- Number of trees
- Maximum depth
- Minimum samples split
- Learning rate for Gradient Boosting
- Fit intercept for Linear Regression

The best parameters for each model are saved in:

```text
reports/best_params.json
```

## Results

The latest training run writes a model comparison table to:

```text
reports/model_comparison.csv
```

Latest verified run:

| Model | Best CV R2 | Test R2 | MAE | MSE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting Regressor | 0.823 | 0.806 | 4.29 | 47.29 | 6.88 |
| Random Forest Regressor | 0.828 | 0.791 | 4.42 | 50.91 | 7.13 |
| Linear Regression | 0.792 | 0.786 | 4.69 | 52.11 | 7.22 |
| Decision Tree Regressor | 0.759 | 0.778 | 4.95 | 54.21 | 7.36 |

Evaluation metrics:

- R2 Score
- MAE
- MSE
- RMSE

The best-performing model is automatically selected using highest test R2 and lowest RMSE as the tie-breaker, then saved to:

```text
models/model.pkl
```

Selected best model: `Gradient Boosting Regressor`

## Visualizations

Generated visualizations:

- Correlation heatmap
- Missing values analysis
- Feature importance plot
- Actual vs predicted plot
- Distribution of student scores
- Model comparison bar chart
- Pairplot analysis

Output folder:

```text
reports/visualizations/
```

## Screenshots

Streamlit app verification screenshot:

![Streamlit App](reports/visualizations/streamlit_app_screenshot.png)

Generated project plots:

![Correlation Heatmap](reports/visualizations/correlation_heatmap.png)
![Feature Importance](reports/visualizations/feature_importance_plot.png)
![Actual vs Predicted](reports/visualizations/actual_vs_predicted.png)
![Model Comparison](reports/visualizations/model_comparison_bar_chart.png)

## Installation Guide

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage Instructions

Train the models:

```bash
python -m src.train
```

Train with the math course dataset:

```bash
python -m src.train --course mat
```

Run the Streamlit app:

```bash
streamlit run app.py
```

Use the sidebar inputs:

- Attendance
- Study Hours
- Previous Scores
- Internet Access
- Parental Education
- Extracurricular Activities

The app returns:

- Predicted Score
- Performance Category
- Confidence Indicator

## Resume Alignment

This project supports these resume bullets:

- Developed a predictive ML model to forecast student academic performance.
- Performed data preprocessing, feature engineering, and visualization on educational datasets.
- Applied regression algorithms using Scikit-learn.
- Improved model accuracy through preprocessing, cross-validation, and hyperparameter tuning.
- Built an interactive Streamlit application for real-time prediction and model insights.

## Future Improvements

- Add model monitoring for prediction drift.
- Add SHAP explainability for individual predictions.
- Build a REST API with FastAPI.
- Add automated unit tests and CI/CD.
- Support more datasets and institution-specific retraining.
- Add database logging for user predictions.

## Deployment Notes

For Streamlit Community Cloud:

1. Push this repository to GitHub.
2. Create a new Streamlit app from the repository.
3. Set the main file path to `app.py`.
4. Keep `models/model.pkl`, `requirements.txt`, and `src/` committed.
5. Deploy.
