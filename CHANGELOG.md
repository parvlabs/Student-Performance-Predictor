# Changelog

## [1.2.0] - 2026-12-12
- Added native Next.js Route Handlers (`/api/overview`, `/api/predict`, `/api/upload`, `/api/reports/csv`, `/api/reports/pdf`, `/api/health`, `/api/template`) for serverless Vercel deployment.
- Pinned Node.js `24.x` in `frontend/package.json` and Vercel project settings.
- Deployed production app to `https://student-performance-predictor-chi-puce.vercel.app`.

## [1.1.0] - 2026-12-04
- Added FastAPI backend (`api.py`) and Next.js 16 + TypeScript + Tailwind + shadcn/ui frontend (`frontend/`).
- Integrated collapsible `Sidebar`, Model $R^2$ gauge, Attendance × Study Hours heatmap, Predicted-vs-Actual & Residuals plots, and What-If sensitivity pills.
- Benchmarked real UCI `student-mat.csv` (395 students) and added `tests/test_api.py` (19 total tests).
- Hardened `POST /api/upload` (5 MB limit, filename sanitization) and tightened CORS rules.

## [1.0.0] - 2026-12-01
- Initial release: synthetic data generator (`generate_data.py`), data cleaning, statistical analysis, Plotly visualizations, scikit-learn training pipeline (`train_model.py`), ReportLab PDF/CSV reporting, and Streamlit dashboard (`app.py`).
