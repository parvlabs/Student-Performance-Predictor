# Student Performance Predictor

An institutional data analytics and machine learning application built with Python, scikit-learn, Plotly, and Streamlit. It analyzes how attendance, daily study hours, assignment averages, and previous exam scores relate to final exam outcomes, compares subject-level performance, predicts final scores with an RMSE-based estimate range, and exports PDF and CSV reports.

## Project Overview

- **Exploratory Analysis:** Descriptive statistics (mean, median, mode, standard deviation, quartiles), Pearson correlation matrix, attendance-band breakdown, and subject-wise comparisons.
- **Data Quality Pipeline:** Automated deduplication, range clipping, median imputation, and IQR outlier flagging.
- **Machine Learning:** Compares `LinearRegression`, `Ridge`, and `RandomForestRegressor` using 5-fold cross-validation and an 80/20 held-out test split with `Pipeline` preprocessing to prevent data leakage.
- **Dashboard and Reporting:** Multi-page Streamlit dashboard with CSV upload validation, single-student score prediction, and downloadable PDF summary reports and CSV prediction exports.

## Installation (Windows PowerShell)

```powershell
cd Student-Performance-Predictor
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

1. **Generate the synthetic dataset (1,000 students, seed 42):**
   ```powershell
   python generate_data.py
   ```
2. **Train and evaluate models (saves `models/best_model.pkl` and `models/metrics.json`):**
   ```powershell
   python train_model.py
   ```
3. **Run unit tests:**
   ```powershell
   pytest -v
   ```
4. **Launch the Next.js + FastAPI Dashboard (recommended):**
   ```powershell
   .\start.ps1
   ```
   Or start the Streamlit fallback dashboard:
   ```powershell
   streamlit run app.py
   ```

## Optional UCI Dataset

The application works out of the box with `dataset/synthetic_students.csv`. If you want to test with real public data, download the **UCI Student Performance Dataset** (`student-mat.csv`) manually from the UCI Machine Learning Repository:
- URL: https://archive.ics.uci.edu/dataset/320/student+performance

Use `load_uci_dataset(Path("path/to/student-mat.csv"))` in `generate_data.py` to map its semicolon-delimited columns (`absences`, `studytime`, `G1`, `G2`, `G3` on a 0-20 scale) to this project's 0-100 schema (`dataset/uci_student_mat.csv`).

## Folder Structure

```text
Student-Performance-Predictor/
├── api.py                  # FastAPI backend for the Next.js UI
├── app.py                  # Streamlit UI entry point (no business logic)
├── config.py               # Paths, constants, thresholds, palette, column names
├── generate_data.py        # Synthetic data generator + UCI mapper
├── train_model.py          # 5-fold CV training, test evaluation, model persistence
├── start.ps1               # One-command launcher (FastAPI + Next.js)
├── requirements.txt        # Pinned Python dependencies
├── .gitignore
├── frontend/               # Next.js + TypeScript + Tailwind + shadcn UI
│   └── components/ui/      # corbel-sales-dashboard.tsx, sidebar.tsx
├── dataset/                # synthetic_students.csv, uci_student_mat.csv
├── modules/
│   ├── data_loader.py      # CSV loading and schema/type/range validation
│   ├── data_cleaning.py    # Deduplication, clipping, median imputation, IQR flags
│   ├── analysis.py         # Descriptive stats, correlations, bands, subjects
│   ├── visualization.py    # Styled Plotly figure builders
│   ├── prediction.py       # Model loading, score prediction, range & category
│   └── report.py           # ReportLab PDF summary and CSV export
├── models/                 # best_model.pkl and metrics.json
├── notebooks/eda.ipynb     # Exploratory data analysis notebook
├── tests/                  # pytest unit tests per module
├── reports/                # Generated PDF/CSV output (gitignored)
└── docs/                   # viva_qa.md, project_report.md, screenshots/
```

## Data Dictionary

| Column | Type | Range | Description |
| :--- | :--- | :--- | :--- |
| `student_id` | string | — | Unique student identifier |
| `attendance` | float | 0 - 100 | Class attendance percentage (ML feature) |
| `study_hours` | float | 0 - 24 | Average daily self-study hours (ML feature) |
| `assignment_avg` | float | 0 - 100 | Average assignment score (ML feature) |
| `previous_score` | float | 0 - 100 | Prior examination score (ML feature) |
| `final_score` | float | 0 - 100 | Target final examination score |
| `math_score` | float | 0 - 100 | Subject score (analysis only, never an ML feature) |
| `science_score` | float | 0 - 100 | Subject score (analysis only, never an ML feature) |
| `computer_score` | float | 0 - 100 | Subject score (analysis only, never an ML feature) |
| `english_score` | float | 0 - 100 | Subject score (analysis only, never an ML feature) |

**Performance Categories:**
- `Excellent`: >= 85
- `Good`: 70 - 84.9
- `Average`: 50 - 69.9
- `Needs Improvement`: < 50

## Model Evaluation Results

Evaluated on 990 cleaned records (80% train / 20% test split, 5-fold CV on training split):

| Model | 5-Fold CV R2 | 5-Fold CV RMSE | Test MAE | Test MSE | Test RMSE | Test R2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression (Best) | 0.7893 | 6.7525 | 4.8551 | 40.0011 | 6.3246 | 0.8061 |
| Ridge Regression | 0.7893 | 6.7524 | 4.8561 | 40.0112 | 6.3254 | 0.8060 |
| Random Forest | 0.7527 | 7.3166 | 5.3445 | 47.4390 | 6.8876 | 0.7700 |

## Limitations and Ethics Notice

Predictions are statistical estimates generated from synthetic or public educational data. They are **not** guarantees of any individual student's outcome and **must not** be used for official grading, academic probation, or disciplinary decisions.

## Screenshot Checklist (`docs/screenshots/`)

- [ ] `01_overview.png` — KPI cards, score histogram, category box plot
- [ ] `02_data_explorer.png` — Cleaning summary, correlation heatmap, records table
- [ ] `03_attendance_study.png` — Scatter plots with trendlines and attendance bands
- [ ] `04_subject_analysis.png` — Subject comparison bar chart and summary table
- [ ] `05_predict_marks.png` — Prediction form and result card with estimated range
- [ ] `06_model_performance.png` — Metrics table, predicted vs actual, residuals, feature importance
- [ ] `07_reports.png` — PDF and CSV download buttons
