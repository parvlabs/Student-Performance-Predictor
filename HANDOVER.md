# Project Handover: Student Performance Predictor

**Status:** Complete, tested, deployed to Vercel, and pushed to GitHub.  
**Location:** `c:\Users\parveer\Downloads\python\Student-Performance-Predictor`  
**Live Production URL:** `https://student-performance-predictor-chi-puce.vercel.app` (Node.js `24.x`)

---

## 1. Quick Start (PowerShell)

```powershell
cd c:\Users\parveer\Downloads\python\Student-Performance-Predictor
.\venv\Scripts\Activate.ps1

# 1. Generate dataset (already generated at dataset/synthetic_students.csv)
python generate_data.py

# 2. Train & evaluate ML models (already saved to models/best_model.pkl & models/metrics.json)
python train_model.py

# 3. Run unit tests (14/14 passing)
pytest -v

# 4. Launch FastAPI + Next.js Corbel Dashboard (recommended)
.\start.ps1

# Or launch Streamlit fallback dashboard
streamlit run app.py
```

---

## 2. Current State & Verified Artifacts

| Artifact | Status | Details |
| :--- | :--- | :--- |
| Virtual Environment (`venv/`) | Ready | Python 3.11.0 with pinned dependencies in `requirements.txt` |
| Synthetic Dataset (`dataset/synthetic_students.csv`) | Generated | 1,000 rows (990 unique + 10 duplicates, ~1% missing, ~2% outliers), seed `42` |
| Trained Model (`models/best_model.pkl`) | Saved | `Linear Regression` pipeline (`SimpleImputer` + `StandardScaler` + `LinearRegression`) |
| Evaluation Metrics (`models/metrics.json`) | Saved | Test `R² = 0.8061`, Test `RMSE = 6.3246`, Test `MAE = 4.8551` |
| Unit Tests (`tests/`) | Passing | 14 tests passing via `pytest -v` (`pytest.ini` sets `pythonpath = .`) |
| Streamlit App (`app.py`) | Ready | Institutional light theme enforced via `.streamlit/config.toml` |

---

## 3. Architecture Summary

- **UI Layer (`app.py`):** Thin Streamlit interface with 7 sidebar pages (`Overview`, `Data Explorer`, `Attendance and Study Analysis`, `Subject Analysis`, `Predict Marks`, `Model Performance`, `Reports`) and CSV upload validation. Contains zero business logic.
- **Configuration (`config.py`):** Centralizes `pathlib.Path` locations, column lists, valid ranges, category thresholds (`>=85` Excellent, `70-84.9` Good, `50-69.9` Average, `<50` Needs Improvement), and the institutional color palette (`#1F4E79` muted navy accent).
- **Business Logic (`modules/`):**
  - `data_loader.py`: CSV loading and strict schema/numeric/range validation (`DataFileNotFoundError`, `EmptyDatasetError`, `DataValidationError`).
  - `data_cleaning.py`: Deduplication, range clipping, median imputation, and IQR outlier flagging (`is_outlier` column + cleaning report dict).
  - `analysis.py`: Descriptive statistics, KPIs, Pearson correlation matrix, attendance-band aggregations, subject comparisons, and top/bottom performers.
  - `visualization.py`: Plotly figure builders with uniform white background, light gridlines, and dark slate typography.
  - `prediction.py`: Loads `best_model.pkl` and `metrics.json` to return `predicted_score`, `category`, and RMSE-based `range_low` / `range_high`.
  - `report.py`: Builds ReportLab PDF summaries (tables + Matplotlib charts) and UTF-8 CSV prediction exports.

---

## 4. Key Design & Ethics Guardrails

- **No Target Leakage:** `subject` columns (`math_score`, `science_score`, `computer_score`, `english_score`) derive from a latent ability factor, not `final_score`, and are never passed to the ML pipeline.
- **No Preprocessing Leakage:** Imputation and scaling happen inside `sklearn.pipeline.Pipeline` fitted only on the 80% training split.
- **Uncertainty & Ethics:** Predictions are displayed as `predicted_score ± test_rmse` with an explicit disclaimer that outputs are statistical estimates and must not be used for official grading or disciplinary decisions.

---

## 5. Remaining Optional Tasks for Submission

1. Capture dashboard screenshots into `docs/screenshots/` using the checklist in `README.md`.
2. Optionally download `student-mat.csv` from UCI (see `README.md`) and run `load_uci_dataset()` if real-data comparison is desired.
3. Review `docs/viva_qa.md` (30 Q&As) and `docs/project_report.md` before final submission.
