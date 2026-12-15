# Student Performance Predictor

[![Python 3.11](https://img.shields.io/badge/Python-3.11-1F4E79?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/pytest-19%20passed-2E7D32?style=flat-square)](tests/)
[![Live Demo](https://img.shields.io/badge/Vercel-Live%20App-000000?style=flat-square&logo=vercel&logoColor=white)](https://student-performance-predictor-chi-puce.vercel.app)

**Live Deployment:** https://student-performance-predictor-chi-puce.vercel.app

An end-to-end **institutional academic analytics and machine learning platform** that quantifies how attendance, daily self-study hours, assignment averages, and prior exam scores relate to final examination outcomes. It pairs a **leakage-free scikit-learn regression pipeline** and **FastAPI** backend with a **Next.js + Tailwind + TypeScript** dashboard (plus a **Streamlit** fallback UI), automated **ReportLab PDF/CSV reporting**, and benchmarks on both synthetic and real **UCI Student Performance** data.

---

## Key Capabilities

- **Leakage-Free ML Pipeline:** Wraps `SimpleImputer(strategy="median")` and `StandardScaler()` inside `sklearn.pipeline.Pipeline` fitted strictly on the 80% training split, evaluated with 5-fold cross-validation across `LinearRegression`, `Ridge`, and `RandomForestRegressor`.
- **Uncertainty-Aware Predictions:** Reports a predicted final score alongside an institutional performance tier (`Excellent`, `Good`, `Average`, `Needs Improvement`) and an RMSE-calibrated range (`prediction ± test_rmse`), plus live **What-If Sensitivity** (`+10% Attendance`, `+1 hr/day Study`).
- **Dual-Stack UI:**
  - **Primary (Next.js 16 + TypeScript + Tailwind + shadcn/ui):** Collapsible sidebar navigation, live cohort filter sliders, Model $R^2$ gauge, Attendance × Study Hours heatmap, Predicted-vs-Actual and Residual diagnostic plots, student detail drawer, and 4 color palettes (`Ocean`, `Mono`, `Pastel`, `Sage`) in Light & Dark modes.
  - **Fallback (Streamlit):** 7-page institutional analytics dashboard with Plotly charts and CSV upload validation.
- **Automated Quality & Reporting:** Deduplication, range clipping, median imputation, IQR outlier flagging, UTF-8 batch prediction CSVs, and multi-section ReportLab PDF summary reports.
- **Real-World Validated:** Benchmarked on both a 1,000-student synthetic cohort (`seed=42`) and the public **UCI Student Performance** dataset (`student-mat.csv`, 395 students).

---

## Dashboard Screenshots

### Cohort Overview & Analytics
![Cohort Overview Dashboard](docs/screenshots/01_overview.png)

### Interactive Score Predictor & What-If Sensitivity
![Predict Final Score](docs/screenshots/02_predict.png)

### Model Benchmarks, Diagnostics & Feature Importance
![Model Performance Diagnostics](docs/screenshots/03_models.png)

---

## System Architecture

```mermaid
flowchart LR
    CSV["Dataset / CSV Upload"] --> Loader["modules/data_loader.py<br/>Schema & Range Validation"]
    Loader --> Cleaner["modules/data_cleaning.py<br/>Dedup, Clip, Impute, IQR Flags"]
    Cleaner --> Analysis["modules/analysis.py<br/>KPIs, Bands, Correlations, Subjects"]
    Cleaner --> Trainer["train_model.py<br/>5-Fold CV + 80/20 Split"]
    Trainer --> Model["models/best_model.pkl<br/>+ metrics.json"]
    Analysis --> API["api.py (FastAPI :8000)"]
    Model --> API
    Analysis --> ST["app.py (Streamlit :8501)"]
    Model --> ST
    API --> UI["frontend/ (Next.js :3000)<br/>Corbel + Collapsible Sidebar"]
```

---

## Quick Start (Windows PowerShell)

### 1. Clone & Setup Python Environment

```powershell
git clone <YOUR_GITHUB_REPO_URL>
cd Student-Performance-Predictor

py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Setup Frontend Dependencies

```powershell
cd frontend
npm install
npm run build
cd ..
```

### 3. Launch the Full Stack (One Command)

```powershell
.\start.ps1
```

This starts:
- **FastAPI Backend:** `http://127.0.0.1:8000`
- **Next.js Dashboard:** `http://localhost:3000`

*(Optional)* To run the standalone **Streamlit** dashboard instead:

```powershell
streamlit run app.py
```

---

## Model Benchmarks

### 1. Synthetic Cohort (990 cleaned records, 80/20 split, 5-fold CV)

| Model | 5-Fold CV $R^2$ | 5-Fold CV RMSE | Test MAE | Test MSE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (Selected)** | **0.7893** | **6.7525** | **4.8551** | **40.0011** | **6.3246** | **0.8061** |
| Ridge Regression | 0.7893 | 6.7524 | 4.8561 | 40.0112 | 6.3254 | 0.8060 |
| Random Forest | 0.7527 | 7.3166 | 5.3445 | 47.4390 | 6.8876 | 0.7700 |

### 2. Real-World UCI Dataset (`student-mat.csv`, 395 records, mapped to 0–100)

| Model | 5-Fold CV $R^2$ | 5-Fold CV RMSE | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8565** | **8.3469** | **5.7197** | **9.0691** | **0.8396** |
| Ridge Regression | 0.8262 | 9.2891 | 6.5553 | 10.2218 | 0.7962 |
| Linear Regression | 0.8263 | 9.2885 | 6.5589 | 10.2247 | 0.7961 |

---

## API Endpoints (`api.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/overview` | Cohort KPIs, distributions, subject stats, correlations, model metrics, and batch predictions |
| `POST` | `/api/predict` | Predicts `final_score`, `category`, and RMSE range from validated habit inputs |
| `POST` | `/api/upload` | Validates, cleans, and activates an uploaded student CSV |
| `GET` | `/api/reports/pdf` | Streams a ReportLab PDF cohort & model summary |
| `GET` | `/api/reports/csv` | Streams batch predictions as UTF-8 CSV |
| `GET` | `/api/template` | Downloads a sample CSV template matching the upload schema |

---

## Testing

All **19** automated tests (14 module unit tests + 5 FastAPI integration tests) pass:

```powershell
pytest -v
```

| Test Suite | Coverage |
| :--- | :--- |
| `tests/test_data_loader.py` | Missing files, empty CSVs, schema, numeric types, domain ranges |
| `tests/test_data_cleaning.py` | Deduplication, clipping, median imputation, IQR outlier flagging |
| `tests/test_analysis.py` | Category boundaries, KPIs, descriptive stats, bands, subject comparison |
| `tests/test_prediction.py` | Single-student RMSE range, batch prediction columns |
| `tests/test_report.py` | ReportLab PDF binary output and UTF-8 CSV serialization |
| `tests/test_api.py` | FastAPI `/api/health`, `/api/overview`, `/api/predict`, `/api/upload`, `/api/reports/*` |

---

## Project Structure

```text
Student-Performance-Predictor/
├── api.py                  # FastAPI REST backend
├── app.py                  # Streamlit fallback UI
├── config.py               # Paths, schemas, thresholds, and palette tokens
├── generate_data.py        # Synthetic data generator + UCI dataset mapper
├── train_model.py          # 5-fold CV training, evaluation, and model persistence
├── start.ps1               # One-command launcher (FastAPI + Next.js)
├── frontend/               # Next.js 16 + TypeScript + Tailwind + shadcn/ui
│   └── components/ui/      # corbel-sales-dashboard.tsx, sidebar.tsx
├── modules/                # Core Python analytics, ML, visualization, and reporting
├── dataset/                # synthetic_students.csv & uci_student_mat.csv
├── models/                 # best_model.pkl (gitignored) & metrics.json
├── notebooks/eda.ipynb     # Exploratory data analysis notebook
├── tests/                  # 19 pytest unit & API tests
└── docs/                   # project_report.md, viva_qa.md (30 Q&As), screenshots/
```

---

## Data Dictionary

| Column | Type | Range | Role |
| :--- | :--- | :--- | :--- |
| `student_id` | string | — | Unique student identifier |
| `attendance` | float | 0 – 100 | Class attendance percentage (ML feature) |
| `study_hours` | float | 0 – 24 | Daily self-study hours (ML feature) |
| `assignment_avg` | float | 0 – 100 | Assignment average score (ML feature) |
| `previous_score` | float | 0 – 100 | Prior examination score (ML feature) |
| `final_score` | float | 0 – 100 | Target final examination score |
| `math_score`, `science_score`, `computer_score`, `english_score` | float | 0 – 100 | Subject scores for independent analysis (never ML features) |

**Performance Tiers:** `Excellent` ($\ge 85$), `Good` ($70\text{--}84.9$), `Average` ($50\text{--}69.9$), `Needs Improvement` ($< 50$).

---

## Documentation & Ethics

- **Full Academic Report:** [docs/project_report.md](docs/project_report.md)
- **Viva Preparation (30 Q&As):** [docs/viva_qa.md](docs/viva_qa.md)
- **Developer & AI Handover:** [HANDOVER.md](HANDOVER.md) | [AGENTS.md](AGENTS.md)

> **Ethics & Limitations Notice:** Predictions are statistical estimates derived from synthetic or public educational data. They are **not** guarantees of individual student outcomes and **must not** be used for official grading, academic probation, or disciplinary decisions.
