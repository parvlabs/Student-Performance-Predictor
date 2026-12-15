"""CSV loading and upload validation for student performance datasets."""

import logging
from pathlib import Path
from typing import IO, Union

import pandas as pd

import config

logger = logging.getLogger(__name__)


class DataFileNotFoundError(FileNotFoundError):
    """Raised when a requested dataset file does not exist."""


class EmptyDatasetError(ValueError):
    """Raised when a loaded CSV contains no rows or no columns."""


class DataValidationError(ValueError):
    """Raised when a dataset fails schema, type, or range validation."""


def load_csv(source: Union[Path, str, IO[bytes], IO[str]]) -> pd.DataFrame:
    """Load a CSV file from disk or an uploaded file-like buffer."""
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise DataFileNotFoundError(f"Dataset file not found: {path}")
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError as exc:
            raise EmptyDatasetError(f"Dataset file is empty: {path}") from exc
    else:
        try:
            df = pd.read_csv(source)
        except pd.errors.EmptyDataError as exc:
            raise EmptyDatasetError("Uploaded CSV file is empty.") from exc

    if df.empty or len(df.columns) == 0:
        raise EmptyDatasetError("Dataset contains no records.")

    logger.info("Loaded dataset with %d rows and %d columns", len(df), len(df.columns))
    return df


def _check_required_columns(df: pd.DataFrame) -> None:
    """Ensure all mandatory predictor and target columns exist."""
    missing = [col for col in config.REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        readable = ", ".join(config.DISPLAY_NAMES.get(c, c) for c in missing)
        raise DataValidationError(f"Missing required column(s): {readable}.")


def _check_numeric_and_ranges(df: pd.DataFrame) -> None:
    """Verify numeric types and valid domain ranges for present columns."""
    cols_to_check = [c for c in config.ALL_NUMERIC_COLUMNS if c in df.columns]
    for col in cols_to_check:
        label = config.DISPLAY_NAMES.get(col, col)
        series = df[col]
        non_null = series.dropna()
        coerced = pd.to_numeric(non_null, errors="coerce")
        if coerced.isna().any():
            bad_count = int(coerced.isna().sum())
            raise DataValidationError(
                f"Column '{label}' contains {bad_count} non-numeric value(s)."
            )

        low, high = config.COLUMN_RANGES[col]
        out_of_range = coerced[(coerced < low) | (coerced > high)]
        if not out_of_range.empty:
            raise DataValidationError(
                f"Column '{label}' has {len(out_of_range)} value(s) outside "
                f"the valid range [{low:g}, {high:g}]."
            )


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, numeric types, and value ranges on a DataFrame."""
    if df is None or df.empty:
        raise EmptyDatasetError("Cannot validate an empty dataset.")
    _check_required_columns(df)
    _check_numeric_and_ranges(df)
    return df


def get_sample_csv_template() -> str:
    """Return a valid sample CSV template matching the required upload schema."""
    return "\n".join(
        [
            "student_id,attendance,study_hours,assignment_avg,previous_score,final_score",
            "STU2001,88.0,4.5,82.0,79.0,84.0",
            "STU2002,72.5,2.5,68.0,65.0,69.5",
            "STU2003,94.0,6.0,91.0,89.0,93.0",
        ]
    ) + "\n"
