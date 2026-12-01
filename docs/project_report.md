# Project Report: Student Performance Predictor

## 1. Abstract
Early identification of academic risk allows educators to offer timely support before final examinations. The **Student Performance Predictor** is an end-to-end Python analytics and machine learning system that examines how attendance, daily study hours, assignment averages, and previous scores relate to final exam outcomes. Using a modular architecture, a scikit-learn regression pipeline, an interactive Streamlit dashboard, and automated ReportLab PDF/CSV reporting, the system achieves a test $R^2$ of **0.8061** (RMSE **6.32** points) on 990 cleaned student records.

## 2. Introduction
Academic institutions collect attendance logs, coursework grades, and prior exam scores, yet these signals are often reviewed in isolation. Combining exploratory data analysis (EDA) with supervised regression provides a structured way to quantify how each factor contributes to final exam performance and to estimate likely score ranges.

## 3. Objectives
- Generate a realistic, reproducible student dataset (1,000 records) with controlled missingness, duplicates, and outliers for demonstrating data cleaning.
- Build a modular, unit-tested Python package covering data loading, validation, cleaning, statistical analysis, Plotly visualization, ML prediction, and PDF/CSV reporting.
- Compare Linear Regression, Ridge Regression, and Random Forest Regressor using 5-fold cross-validation and a held-out test set without data leakage.
- Present all insights in a clean, institutional Streamlit dashboard with CSV upload support.

## 4. Methodology
1. **Data Generation:** A latent ability factor drives correlated academic behaviors (`attendance`, `study_hours`, `assignment_avg`, `previous_score`) with independent Gaussian noise so pairwise correlations remain realistic ($0.48 - 0.57$). `final_score` combines weighted features, mild nonlinearity in `study_hours`, Gaussian noise, and ~2% outliers. Subject scores derive from ability plus subject-specific noise and are never used as ML features.
2. **Data Validation and Cleaning:** Uploaded and local CSVs are validated for required columns, numeric types, and domain bounds. Cleaning removes duplicates, clips out-of-range values, imputes missing numerics with column medians, and flags IQR outliers.
3. **Model Training and Selection:** An 80/20 train-test split (`random_state=42`) isolates the test set. Each candidate model is wrapped in a `Pipeline` (`SimpleImputer` + `StandardScaler` + estimator) and evaluated via 5-fold cross-validation before final testing.
4. **Uncertainty-Aware Prediction:** Instead of presenting a single exact score as a guarantee, the predictor reports `predicted_score`, a performance category (`Excellent`, `Good`, `Average`, `Needs Improvement`), and an estimated range (`prediction +/- test RMSE`).

## 5. Implementation
The codebase separates concerns cleanly:
- `config.py`: Centralizes paths, column names, thresholds, and color palette.
- `modules/data_loader.py` and `modules/data_cleaning.py`: Handle I/O, validation exceptions, and cleaning reports.
- `modules/analysis.py` and `modules/visualization.py`: Compute descriptive statistics, correlations, attendance bands, subject comparisons, and Plotly figures.
- `train_model.py` and `modules/prediction.py`: Train pipelines, persist `best_model.pkl` and `metrics.json`, and serve predictions.
- `modules/report.py`: Generates PDF summaries (tables + Matplotlib charts) and batch prediction CSVs.
- `app.py`: Thin Streamlit UI with 7 navigation pages and `@st.cache_data` / `@st.cache_resource` caching.

## 6. Results
On the cleaned 990-record dataset (792 train, 198 test):

| Model | 5-Fold CV R2 | 5-Fold CV RMSE | Test MAE | Test RMSE | Test R2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 0.7893 | 6.7525 | 4.8551 | 6.3246 | 0.8061 |
| Ridge Regression | 0.7893 | 6.7524 | 4.8561 | 6.3254 | 0.8060 |
| Random Forest | 0.7527 | 7.3166 | 5.3445 | 6.8876 | 0.7700 |

**Linear Regression** was selected as the best model (`Test R2 = 0.8061`, `Test RMSE = 6.3246`). All 19 `pytest` unit and API tests pass.

### Real-World Benchmark: UCI Student Performance Dataset
Using `load_uci_dataset()` in `generate_data.py`, we mapped the public UCI `student-mat.csv` (395 students, scaled from 0–20 to 0–100) to `dataset/uci_student_mat.csv` and ran the exact same 80/20 + 5-fold CV pipeline:

| Model | 5-Fold CV R2 | 5-Fold CV RMSE | Test MAE | Test RMSE | Test R2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 0.8263 | 9.2885 | 6.5589 | 10.2247 | 0.7961 |
| Ridge Regression | 0.8262 | 9.2891 | 6.5553 | 10.2218 | 0.7962 |
| Random Forest | 0.8565 | 8.3469 | 5.7197 | 9.0691 | 0.8396 |

On the real UCI data, **Random Forest** achieves the highest $R^2$ (**0.8396**) and lowest RMSE (**9.07**), capturing nonlinear dropout effects (such as `G3 = 0` cases) better than linear models.

## 7. Conclusion
The Student Performance Predictor demonstrates an end-to-end, reproducible data science workflow suitable for academic evaluation. Modularity, strict leakage prevention, and clear uncertainty communication make the system reliable and easy to maintain.

## 8. Future Scope
- Integrate longitudinal multi-semester tracking and early-warning alerts.
- Support calibration against real institutional LMS exports while preserving student privacy.
- Add SHAP or partial-dependence explanations for individual predictions.

## 9. References
1. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
2. Cortez, P., & Silva, A., *Using Data Mining to Predict Secondary School Student Performance*, EUROSIS, 2008 (UCI Dataset).
3. McKinney, W., *Data Structures for Statistical Computing in Python (pandas)*, SciPy, 2010.
4. Streamlit Documentation: https://docs.streamlit.io/
