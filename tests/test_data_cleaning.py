"""Unit tests for modules.data_cleaning."""

import numpy as np
import pandas as pd

from modules.data_cleaning import clean_student_data


def test_clean_student_data_dedup_impute_clip_and_outliers() -> None:
    df = pd.DataFrame(
        {
            "student_id": ["S1", "S1", "S2", "S3", "S4", "S5"],
            "attendance": [80.0, 80.0, np.nan, 110.0, 75.0, 82.0],
            "study_hours": [3.0, 3.0, 4.0, 3.5, 3.2, 20.0],
            "assignment_avg": [70.0, 70.0, 72.0, 74.0, 68.0, 75.0],
            "previous_score": [65.0, 65.0, 68.0, 70.0, 66.0, 72.0],
            "final_score": [72.0, 72.0, 75.0, 78.0, 70.0, 99.0],
        }
    )

    cleaned, report = clean_student_data(df)

    assert report["initial_rows"] == 6
    assert report["duplicates_removed"] == 1
    assert report["total_missing_imputed"] == 1
    assert report["values_clipped"] == 1
    assert report["outliers_flagged"] >= 1
    assert report["final_rows"] == 5
    assert cleaned["attendance"].isna().sum() == 0
    assert cleaned["attendance"].max() <= 100.0
    assert "is_outlier" in cleaned.columns
