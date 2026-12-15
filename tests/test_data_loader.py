"""Unit tests for modules.data_loader."""

from pathlib import Path

import pandas as pd
import pytest

from modules.data_loader import (
    DataFileNotFoundError,
    DataValidationError,
    EmptyDatasetError,
    get_sample_csv_template,
    load_csv,
    validate_dataframe,
)


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "attendance": [80.0, 90.0],
            "study_hours": [3.0, 5.0],
            "assignment_avg": [75.0, 88.0],
            "previous_score": [70.0, 85.0],
            "final_score": [76.0, 89.0],
        }
    )


def test_load_csv_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataFileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_load_csv_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDatasetError):
        load_csv(empty_file)


def test_validate_dataframe_success() -> None:
    df = _valid_df()
    validated = validate_dataframe(df)
    assert len(validated) == 2


def test_validate_dataframe_missing_column() -> None:
    df = _valid_df().drop(columns=["attendance"])
    with pytest.raises(DataValidationError, match="Missing required column"):
        validate_dataframe(df)


def test_validate_dataframe_out_of_range() -> None:
    df = _valid_df()
    df.loc[0, "study_hours"] = 30.0
    with pytest.raises(DataValidationError, match="outside the valid range"):
        validate_dataframe(df)


def test_validate_dataframe_non_numeric() -> None:
    df = _valid_df()
    df["attendance"] = ["eighty", "ninety"]
    with pytest.raises(DataValidationError, match="non-numeric"):
        validate_dataframe(df)


def test_get_sample_csv_template_is_valid(tmp_path: Path) -> None:
    sample_file = tmp_path / "template.csv"
    sample_file.write_text(get_sample_csv_template(), encoding="utf-8")
    df = load_csv(sample_file)
    validated = validate_dataframe(df)
    assert len(validated) == 3
