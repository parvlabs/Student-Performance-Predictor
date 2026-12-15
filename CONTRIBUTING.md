# Contributing

## Local Development Setup

1. **Python Backend (Python 3.11):**
   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pytest -v
   ```

2. **Next.js Frontend (Node.js 24.x):**
   ```powershell
   cd frontend
   npm install
   npm run build
   ```

## Engineering Guidelines
- Keep all business logic inside `modules/` — `app.py` and `api.py` should stay thin.
- Never include `SUBJECT_COLUMNS` in ML feature lists (`config.FEATURE_COLUMNS`).
- Keep preprocessing (`SimpleImputer`, `StandardScaler`) inside `sklearn.pipeline.Pipeline`.
- Run `pytest -v` and `npm run build` before committing changes.
