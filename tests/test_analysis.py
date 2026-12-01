"""Unit tests for modules.analysis."""

import pandas as pd

from modules.analysis import (
    add_performance_category,
    analyze_attendance_bands,
    categorize_score,
    compare_subjects,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_kpis,
    get_top_and_bottom_performers,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "student_id": ["S1", "S2", "S3", "S4"],
            "attendance": [55.0, 70.0, 85.0, 95.0],
            "study_hours": [1.5, 3.0, 4.5, 6.0],
            "assignment_avg": [45.0, 65.0, 78.0, 92.0],
            "previous_score": [40.0, 60.0, 75.0, 90.0],
            "final_score": [45.0, 62.0, 78.0, 91.0],
            "math_score": [42.0, 65.0, 80.0, 94.0],
            "science_score": [48.0, 60.0, 77.0, 89.0],
        }
    )


def test_categorize_score_boundaries() -> None:
    assert categorize_score(85.0) == "Excellent"
    assert categorize_score(70.0) == "Good"
    assert categorize_score(50.0) == "Average"
    assert categorize_score(49.9) == "Needs Improvement"


def test_kpis_and_descriptive_stats() -> None:
    df = _sample_df()
    kpis = compute_kpis(df)
    assert kpis["total_students"] == 4
    assert kpis["pass_rate"] == 75.0

    stats = compute_descriptive_stats(df)
    assert not stats.empty
    assert "Mean" in stats.columns
    assert "Q1 (25%)" in stats.columns


def test_correlations_bands_subjects_and_top_bottom() -> None:
    df = add_performance_category(_sample_df())
    corr = compute_correlation_matrix(df)
    assert corr.shape == (5, 5)

    bands = analyze_attendance_bands(df)
    assert len(bands) == 4

    subjects = compare_subjects(df)
    assert list(subjects["Subject"]) == ["Mathematics", "Science"]

    top, bottom = get_top_and_bottom_performers(df, n=2)
    assert len(top) == 2
    assert len(bottom) == 2
    assert top.iloc[0]["student_id"] == "S4"
    assert bottom.iloc[0]["student_id"] == "S1"
