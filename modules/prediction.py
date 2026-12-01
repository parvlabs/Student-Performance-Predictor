"""Model loading, score prediction, range estimation, and categorization."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

import config
from modules.analysis import categorize_score

logger = logging.getLogger(__name__)


def load_model(model_path: Path = config.MODEL_PATH) -> Any:
    """Load the serialized scikit-learn prediction pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run train_model.py first."
        )
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = config.METRICS_PATH) -> dict[str, Any]:
    """Load saved evaluation metrics and diagnostics from JSON."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at {metrics_path}. Run train_model.py first."
        )
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def predict_student_score(
    attendance: float,
    study_hours: float,
    assignment_avg: float,
    previous_score: float,
    model: Optional[Any] = None,
    rmse: Optional[float] = None,
) -> dict[str, Any]:
    """Predict a student's final score, category, and RMSE-based range."""
    active_model = model if model is not None else load_model()
    if rmse is None:
        try:
            rmse = float(load_metrics().get("best_test_rmse", 7.0))
        except FileNotFoundError:
            rmse = 7.0

    features_df = pd.DataFrame(
        [
            {
                "attendance": float(attendance),
                "study_hours": float(study_hours),
                "assignment_avg": float(assignment_avg),
                "previous_score": float(previous_score),
            }
        ]
    )

    raw_pred = float(active_model.predict(features_df)[0])
    predicted = round(float(np.clip(raw_pred, 0.0, 100.0)), 1)
    range_low = round(float(np.clip(predicted - rmse, 0.0, 100.0)), 1)
    range_high = round(float(np.clip(predicted + rmse, 0.0, 100.0)), 1)

    return {
        "predicted_score": predicted,
        "category": categorize_score(predicted),
        "range_low": range_low,
        "range_high": range_high,
        "rmse": round(float(rmse), 1),
    }


def predict_batch(
    df: pd.DataFrame,
    model: Optional[Any] = None,
    rmse: Optional[float] = None,
) -> pd.DataFrame:
    """Generate predicted scores, ranges, and categories for a DataFrame."""
    active_model = model if model is not None else load_model()
    if rmse is None:
        try:
            rmse = float(load_metrics().get("best_test_rmse", 7.0))
        except FileNotFoundError:
            rmse = 7.0

    result = df.copy()
    preds = np.clip(active_model.predict(result[config.FEATURE_COLUMNS]), 0.0, 100.0)
    result["predicted_score"] = np.round(preds, 1)
    result["range_low"] = np.round(np.clip(preds - rmse, 0.0, 100.0), 1)
    result["range_high"] = np.round(np.clip(preds + rmse, 0.0, 100.0), 1)
    result["predicted_category"] = [
        categorize_score(float(val)) for val in result["predicted_score"]
    ]
    return result
