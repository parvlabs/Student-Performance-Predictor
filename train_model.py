"""Train, cross-validate, evaluate, and persist the best student score model."""

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from modules.data_cleaning import clean_student_data
from modules.data_loader import load_csv

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create candidate sklearn Pipelines so preprocessing stays inside CV/train."""
    return {
        "Linear Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Ridge Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=config.RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_leaf=4,
                        random_state=config.RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _extract_feature_importance(pipeline: Pipeline) -> dict[str, float]:
    """Compute normalized feature importances from coefficients or tree splits."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        raw = np.abs(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(estimator.coef_)
    else:
        raw = np.ones(len(config.FEATURE_COLUMNS))

    total = float(np.sum(raw)) or 1.0
    return {
        col: round(float(val / total), 4)
        for col, val in zip(config.FEATURE_COLUMNS, raw)
    }


def _evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run 5-fold CV on train split, then fit on train and evaluate on test."""
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=("r2", "neg_root_mean_squared_error"),
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "model_name": name,
        "cv_r2_mean": round(float(np.mean(cv_scores["test_r2"])), 4),
        "cv_rmse_mean": round(
            float(-np.mean(cv_scores["test_neg_root_mean_squared_error"])), 4
        ),
        "test_mae": round(mae, 4),
        "test_mse": round(mse, 4),
        "test_rmse": round(rmse, 4),
        "test_r2": round(r2, 4),
    }
    return metrics, y_pred


def train_and_save(data_path: pd.DataFrame | None = None) -> dict[str, Any]:
    """Train all candidate models, select the best, and save artifacts."""
    df = data_path if data_path is not None else load_csv(config.SYNTHETIC_DATA_PATH)
    cleaned_df, _ = clean_student_data(df)

    x = cleaned_df[config.FEATURE_COLUMNS]
    y = cleaned_df[config.TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    pipelines = _build_candidate_pipelines()
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, tuple[Pipeline, np.ndarray]] = {}

    for name, pipeline in pipelines.items():
        metrics, y_pred = _evaluate_pipeline(name, pipeline, x_train, y_train, x_test, y_test)
        results.append(metrics)
        fitted_models[name] = (pipeline, y_pred)
        logger.info(
            "%s -> Test R2: %.4f | RMSE: %.4f | MAE: %.4f",
            name,
            metrics["test_r2"],
            metrics["test_rmse"],
            metrics["test_mae"],
        )

    best_entry = max(results, key=lambda r: r["test_r2"])
    best_name = best_entry["model_name"]
    best_pipeline, best_pred = fitted_models[best_name]
    residuals = y_test.to_numpy() - best_pred

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, config.MODEL_PATH)

    payload: dict[str, Any] = {
        "best_model": best_name,
        "best_test_rmse": best_entry["test_rmse"],
        "best_test_r2": best_entry["test_r2"],
        "features": config.FEATURE_COLUMNS,
        "models": results,
        "feature_importance": _extract_feature_importance(best_pipeline),
        "test_actual": [round(float(v), 2) for v in y_test.to_numpy()],
        "test_predicted": [round(float(v), 2) for v in best_pred],
        "test_residuals": [round(float(v), 2) for v in residuals],
    }

    with config.METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.info("Saved best model (%s) to %s", best_name, config.MODEL_PATH)
    return payload


if __name__ == "__main__":
    train_and_save()
