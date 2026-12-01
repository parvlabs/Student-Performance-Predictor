# AGENTS.md — AI Project Context

This file provides a complete, self-contained specification of **Student Performance Predictor** so any AI coding assistant can understand the codebase, invariants, and conventions immediately.

## Project Purpose
An institutional academic analytics and ML prediction dashboard built with Python 3.11, pandas, scikit-learn, Plotly, ReportLab, and Streamlit. It analyzes how `attendance`, `study_hours`, `assignment_avg`, and `previous_score` relate to `final_score`, compares subject scores, predicts final exam scores with an RMSE-based uncertainty range, and exports PDF/CSV reports.

## Directory & File Map
- `config.py` — Single source of truth for paths (`pathlib.Path`), column schemas, domain ranges, category thresholds, and UI color palette.
- `generate_data.py` — Generates `dataset/synthetic_students.csv` (1,000 rows, `RANDOM_STATE=42`) from a latent `ability` factor; also provides `load_uci_dataset()` for UCI `student-mat.csv`.
- `train_model.py` — Splits data 80/20 (`random_state=42`), evaluates `LinearRegression`, `Ridge`, and `RandomForestRegressor` with 5-fold CV, and saves `models/best_model.pkl` + `models/metrics.json`.
- `api.py` — FastAPI REST server exposing `/api/overview`, `/api/predict`, `/api/upload`, `/api/reports/pdf`, and `/api/reports/csv` from `modules/*`.
- `frontend/` — Next.js 16 + TypeScript + Tailwind CSS + shadcn/ui frontend (`components/ui/corbel-sales-dashboard.tsx`, `components/ui/sidebar.tsx`).
- `start.ps1` — One-command PowerShell launcher for FastAPI (`:8000`) and Next.js (`:3000`).
- `app.py` — Streamlit UI entry point. Must contain **only** UI layout, caching (`@st.cache_data`, `@st.cache_resource`), and calls to `modules/*`.
- `modules/data_loader.py` — `load_csv()`, `validate_dataframe()`, and custom exceptions (`DataFileNotFoundError`, `EmptyDatasetError`, `DataValidationError`).
- `modules/data_cleaning.py` — `clean_student_data()` -> `(cleaned_df, report_dict)` (dedup, clip, median impute, IQR outlier flag).
- `modules/analysis.py` — `categorize_score()`, `add_performance_category()`, `compute_kpis()`, `compute_descriptive_stats()`, `compute_correlation_matrix()`, `analyze_attendance_bands()`, `compare_subjects()`, `get_top_and_bottom_performers()`.
- `modules/visualization.py` — Plotly chart builders (`plot_attendance_vs_score`, `plot_study_hours_vs_score`, `plot_score_histogram`, `plot_subject_comparison`, `plot_correlation_heatmap`, `plot_category_boxplot`, `plot_attendance_band_bar`, `plot_predicted_vs_actual`, `plot_residuals`, `plot_feature_importance`).
- `modules/prediction.py` — `load_model()`, `load_metrics()`, `predict_student_score()`, `predict_batch()`.
- `modules/report.py` — `generate_pdf_report()`, `generate_predictions_csv()`.
- `.streamlit/config.toml` — Enforces light institutional theme (`#FFFFFF` / `#F8FAFC` / `#1E293B` / `#1F4E79`) and disables Windows file watcher (`fileWatcherType = "none"`).
- `pytest.ini` — Configures `pythonpath = .` and `testpaths = tests`.
- `tests/` — Unit tests for `data_loader`, `data_cleaning`, `analysis`, `prediction`, and `report`.
- `notebooks/eda.ipynb` — Exploratory data analysis notebook.
- `docs/viva_qa.md` & `docs/project_report.md` — Academic documentation.

## Non-Negotiable Invariants
1. **ML Feature Boundary:** Models must ONLY use `config.FEATURE_COLUMNS` (`["attendance", "study_hours", "assignment_avg", "previous_score"]`). Never include `SUBJECT_COLUMNS` as ML features.
2. **No Data Leakage:** All imputation and scaling must remain inside `sklearn.pipeline.Pipeline` fitted only on the training split.
3. **No Business Logic in `app.py`:** Keep all data processing, metrics, and chart construction in `modules/`.
4. **UI Standards:** Light institutional theme only (`#1F4E79` navy accent, `#1E293B` slate text, `#FFFFFF` background). No emojis, no pie charts, no 3D charts, no exclamation marks in UI copy.
5. **Uncertainty & Ethics:** Always display `predicted_score` alongside `range_low`–`range_high` (`± test_rmse`) and `config.ETHICS_DISCLAIMER`.

## Verification Commands
```powershell
.\venv\Scripts\python.exe generate_data.py
.\venv\Scripts\python.exe train_model.py
.\venv\Scripts\pytest.exe -v
.\venv\Scripts\python.exe -m streamlit run app.py
```
