"""FastAPI backend exposing Student Performance Predictor analytics and ML endpoints."""

import io
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

import config
from modules.analysis import (
    add_performance_category,
    analyze_attendance_bands,
    compare_subjects,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_kpis,
)
from modules.data_cleaning import clean_student_data
from modules.data_loader import (
    DataValidationError,
    EmptyDatasetError,
    get_sample_csv_template,
    load_csv,
    validate_dataframe,
)
from modules.prediction import load_metrics, load_model, predict_batch, predict_student_score
from modules.report import generate_pdf_report, generate_predictions_csv

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Student Performance Predictor API")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB limit for uploaded CSVs


class PredictRequest(BaseModel):
    """Validated prediction request payload."""

    attendance: float = Field(ge=0.0, le=100.0)
    study_hours: float = Field(ge=0.0, le=24.0)
    assignment_avg: float = Field(ge=0.0, le=100.0)
    previous_score: float = Field(ge=0.0, le=100.0)


def _load_initial_state() -> dict[str, Any]:
    raw_df = load_csv(config.SYNTHETIC_DATA_PATH)
    validate_dataframe(raw_df)
    cleaned_df, report = clean_student_data(raw_df)
    return {
        "df": add_performance_category(cleaned_df),
        "cleaning_report": report,
        "source_label": "Synthetic data for demonstration",
        "model": load_model(),
        "metrics": load_metrics(),
    }


STATE: dict[str, Any] = _load_initial_state()


@app.get("/api/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return cohort KPIs, distributions, subject stats, model metrics, and records."""
    df: pd.DataFrame = STATE["df"]
    kpis = compute_kpis(df)
    cat_counts = (
        df["performance_category"]
        .value_counts()
        .reindex(config.CATEGORY_ORDER, fill_value=0)
        .to_dict()
    )
    bands = analyze_attendance_bands(df).to_dict(orient="records")
    subjects = compare_subjects(df).to_dict(orient="records")
    corr = compute_correlation_matrix(df)
    stats = compute_descriptive_stats(df).to_dict(orient="records")
    predicted_df = predict_batch(
        df,
        model=STATE["model"],
        rmse=STATE["metrics"].get("best_test_rmse"),
    )
    records = (
        predicted_df.drop(columns=["is_outlier"], errors="ignore")
        .round(1)
        .to_dict(orient="records")
    )

    return {
        "source_label": STATE["source_label"],
        "disclaimer": config.ETHICS_DISCLAIMER,
        "kpis": kpis,
        "cleaning_report": STATE["cleaning_report"],
        "category_counts": {str(k): int(v) for k, v in cat_counts.items()},
        "attendance_bands": bands,
        "subjects": subjects,
        "correlation": {
            "labels": list(corr.columns),
            "matrix": corr.values.tolist(),
        },
        "descriptive_stats": stats,
        "metrics": STATE["metrics"],
        "students": records,
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    """Predict a student's final score, category, and RMSE-based range."""
    result = predict_student_score(
        attendance=req.attendance,
        study_hours=req.study_hours,
        assignment_avg=req.assignment_avg,
        previous_score=req.previous_score,
        model=STATE["model"],
        rmse=STATE["metrics"].get("best_test_rmse"),
    )
    result["disclaimer"] = config.ETHICS_DISCLAIMER
    return result


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate, clean, and activate an uploaded student CSV dataset."""
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded CSV exceeds the 5 MB size limit.")
    safe_name = Path(file.filename or "upload.csv").name[:80]
    try:
        raw_df = load_csv(io.BytesIO(content))
        validate_dataframe(raw_df)
        cleaned_df, report = clean_student_data(raw_df)
    except (EmptyDatasetError, DataValidationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATE["df"] = add_performance_category(cleaned_df)
    STATE["cleaning_report"] = report
    STATE["source_label"] = f"Uploaded CSV ({safe_name})"
    return get_overview()


@app.get("/api/reports/pdf")
def download_pdf() -> Response:
    """Generate and return the institutional PDF summary report."""
    pdf_bytes = generate_pdf_report(
        STATE["df"],
        metrics=STATE["metrics"],
        data_source_label=STATE["source_label"],
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=student_performance_report.pdf"},
    )


@app.get("/api/reports/csv")
def download_csv() -> Response:
    """Generate and return batch predictions as a downloadable CSV."""
    preds_df = predict_batch(
        STATE["df"],
        model=STATE["model"],
        rmse=STATE["metrics"].get("best_test_rmse"),
    )
    csv_bytes = generate_predictions_csv(preds_df)
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=student_predictions.csv"},
    )


@app.get("/api/template")
def download_template() -> Response:
    """Return a sample CSV template matching the upload validation schema."""
    return Response(
        content=get_sample_csv_template().encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=student_template.csv"},
    )
