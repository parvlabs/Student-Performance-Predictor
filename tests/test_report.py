"""Unit tests for modules.report."""

from pathlib import Path

import pandas as pd

from modules.report import generate_pdf_report, generate_predictions_csv


def _sample_report_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "student_id": ["S1", "S2", "S3"],
            "attendance": [65.0, 80.0, 92.0],
            "study_hours": [2.0, 4.0, 6.0],
            "assignment_avg": [60.0, 75.0, 90.0],
            "previous_score": [58.0, 74.0, 88.0],
            "final_score": [61.0, 77.0, 91.0],
        }
    )


def test_generate_predictions_csv(tmp_path: Path) -> None:
    df = _sample_report_df()
    out_path = tmp_path / "preds.csv"
    csv_bytes = generate_predictions_csv(df, output_path=out_path)
    assert out_path.exists()
    assert b"student_id,attendance" in csv_bytes


def test_generate_pdf_report(tmp_path: Path) -> None:
    df = _sample_report_df()
    metrics = {
        "best_model": "Ridge Regression",
        "models": [
            {
                "model_name": "Ridge Regression",
                "cv_r2_mean": 0.81,
                "cv_rmse_mean": 5.5,
                "test_mae": 4.2,
                "test_mse": 29.0,
                "test_rmse": 5.4,
                "test_r2": 0.82,
            }
        ],
    }
    out_path = tmp_path / "summary.pdf"
    pdf_bytes = generate_pdf_report(df, metrics=metrics, output_path=out_path)
    assert out_path.exists()
    assert pdf_bytes.startswith(b"%PDF")
