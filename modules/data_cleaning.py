"""Data cleaning pipeline: deduplication, clipping, imputation, and IQR flags."""

import logging
from typing import Any

import numpy as np
import pandas as pd

import config
from modules.data_loader import EmptyDatasetError

logger = logging.getLogger(__name__)


def _clip_to_ranges(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, int]:
    """Clip numeric values to valid domain bounds and count clipped cells."""
    result = df.copy()
    clipped_count = 0
    for col in columns:
        if col not in result.columns or col not in config.COLUMN_RANGES:
            continue
        low, high = config.COLUMN_RANGES[col]
        series = pd.to_numeric(result[col], errors="coerce")
        out_mask = series.notna() & ((series < low) | (series > high))
        clipped_count += int(out_mask.sum())
        result[col] = series.clip(lower=low, upper=high)
    return result, clipped_count


def _impute_medians(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fill missing numeric values with each column's median."""
    result = df.copy()
    imputed_counts: dict[str, int] = {}
    for col in columns:
        if col not in result.columns:
            continue
        missing_count = int(result[col].isna().sum())
        if missing_count > 0:
            median_val = float(result[col].median())
            result[col] = result[col].fillna(median_val)
            imputed_counts[col] = missing_count
    return result, imputed_counts


def _flag_iqr_outliers(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> tuple[pd.DataFrame, int]:
    """Flag rows containing IQR outliers without dropping them from analysis."""
    result = df.copy()
    outlier_mask = pd.Series(False, index=result.index)
    for col in columns:
        if col not in result.columns:
            continue
        q1 = result[col].quantile(0.25)
        q3 = result[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or np.isnan(iqr):
            continue
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        outlier_mask |= (result[col] < lower) | (result[col] > upper)

    result["is_outlier"] = outlier_mask
    return result, int(outlier_mask.sum())


def clean_student_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean student data and return the cleaned DataFrame plus a report dict."""
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot clean an empty dataset.")

    initial_rows = len(df)
    deduped = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(deduped)

    numeric_cols = [c for c in config.ALL_NUMERIC_COLUMNS if c in deduped.columns]
    clipped, values_clipped = _clip_to_ranges(deduped, numeric_cols)
    imputed, imputed_by_col = _impute_medians(clipped, numeric_cols)

    iqr_cols = [c for c in config.REQUIRED_COLUMNS if c in imputed.columns]
    cleaned, outliers_flagged = _flag_iqr_outliers(imputed, iqr_cols)

    report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_imputed": imputed_by_col,
        "total_missing_imputed": sum(imputed_by_col.values()),
        "values_clipped": values_clipped,
        "outliers_flagged": outliers_flagged,
        "final_rows": len(cleaned),
    }
    logger.info(
        "Cleaned dataset: %d -> %d rows (%d duplicates, %d imputed, %d outliers)",
        initial_rows,
        len(cleaned),
        duplicates_removed,
        report["total_missing_imputed"],
        outliers_flagged,
    )
    return cleaned, report
