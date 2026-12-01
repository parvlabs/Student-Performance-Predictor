"""Unit tests for modules.prediction."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from modules.prediction import predict_batch, predict_student_score


def _dummy_model() -> LinearRegression:
    x = pd.DataFrame(
        {
            "attendance": [50.0, 70.0, 90.0],
            "study_hours": [1.0, 3.0, 5.0],
            "assignment_avg": [50.0, 70.0, 90.0],
            "previous_score": [50.0, 70.0, 90.0],
        }
    )
    y = np.array([50.0, 70.0, 90.0])
    return LinearRegression().fit(x, y)


def test_predict_student_score_range_and_category() -> None:
    model = _dummy_model()
    result = predict_student_score(
        attendance=90.0,
        study_hours=5.0,
        assignment_avg=90.0,
        previous_score=90.0,
        model=model,
        rmse=6.0,
    )
    assert result["predicted_score"] == 90.0
    assert result["category"] == "Excellent"
    assert result["range_low"] == 84.0
    assert result["range_high"] == 96.0


def test_predict_batch_adds_expected_columns() -> None:
    model = _dummy_model()
    df = pd.DataFrame(
        {
            "attendance": [60.0, 85.0],
            "study_hours": [2.0, 4.5],
            "assignment_avg": [60.0, 85.0],
            "previous_score": [60.0, 85.0],
        }
    )
    out = predict_batch(df, model=model, rmse=5.0)
    assert "predicted_score" in out.columns
    assert "range_low" in out.columns
    assert "range_high" in out.columns
    assert "predicted_category" in out.columns
    assert len(out) == 2
