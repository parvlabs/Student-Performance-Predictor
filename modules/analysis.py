"""Descriptive statistics, correlations, attendance bands, and subject analysis."""

from typing import Any

import numpy as np
import pandas as pd

import config


def categorize_score(score: float) -> str:
    """Map a numeric final score (0-100) to an institutional category."""
    if score >= config.CATEGORY_THRESHOLDS["Excellent"]:
        return "Excellent"
    if score >= config.CATEGORY_THRESHOLDS["Good"]:
        return "Good"
    if score >= config.CATEGORY_THRESHOLDS["Average"]:
        return "Average"
    return "Needs Improvement"


def add_performance_category(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with a categorical `performance_category` column."""
    result = df.copy()
    if config.TARGET_COLUMN in result.columns:
        result["performance_category"] = pd.Categorical(
            result[config.TARGET_COLUMN].apply(categorize_score),
            categories=config.CATEGORY_ORDER,
            ordered=True,
        )
    return result


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, median, mode, std, and quartiles for numeric columns."""
    cols = [c for c in config.ALL_NUMERIC_COLUMNS if c in df.columns]
    rows: list[dict[str, Any]] = []
    for col in cols:
        series = df[col].dropna()
        mode_vals = series.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        rows.append(
            {
                "Metric": config.DISPLAY_NAMES.get(col, col),
                "Count": int(series.count()),
                "Mean": round(float(series.mean()), 1),
                "Median": round(float(series.median()), 1),
                "Mode": round(mode_val, 1),
                "Std Dev": round(float(series.std()), 1),
                "Q1 (25%)": round(float(series.quantile(0.25)), 1),
                "Q3 (75%)": round(float(series.quantile(0.75)), 1),
                "Min": round(float(series.min()), 1),
                "Max": round(float(series.max()), 1),
            }
        )
    return pd.DataFrame(rows)


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Return top-level KPI metrics for the dashboard header."""
    total = int(len(df))
    avg_score = float(df[config.TARGET_COLUMN].mean()) if total > 0 else 0.0
    avg_att = float(df["attendance"].mean()) if total > 0 else 0.0
    pass_rate = (
        float((df[config.TARGET_COLUMN] >= config.PASS_THRESHOLD).mean() * 100.0)
        if total > 0
        else 0.0
    )
    return {
        "total_students": total,
        "avg_final_score": round(avg_score, 1),
        "avg_attendance": round(avg_att, 1),
        "pass_rate": round(pass_rate, 1),
    }


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation matrix for predictor and target columns."""
    cols = [c for c in config.REQUIRED_COLUMNS if c in df.columns]
    corr = df[cols].corr(method="pearson").round(2)
    corr.index = [config.DISPLAY_NAMES.get(c, c) for c in corr.index]
    corr.columns = [config.DISPLAY_NAMES.get(c, c) for c in corr.columns]
    return corr


def analyze_attendance_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate student count, average score, and pass rate by attendance band."""
    working = df.copy()
    working["attendance_band"] = pd.cut(
        working["attendance"],
        bins=config.ATTENDANCE_BINS,
        labels=config.ATTENDANCE_LABELS,
        include_lowest=True,
    )
    grouped = (
        working.groupby("attendance_band", observed=False)
        .agg(
            Students=(config.TARGET_COLUMN, "count"),
            Avg_Final_Score=(config.TARGET_COLUMN, "mean"),
            Avg_Study_Hours=("study_hours", "mean"),
            Pass_Rate=(
                config.TARGET_COLUMN,
                lambda s: (s >= config.PASS_THRESHOLD).mean() * 100.0
                if len(s) > 0
                else 0.0,
            ),
        )
        .reset_index()
    )
    grouped = grouped.rename(
        columns={
            "attendance_band": "Attendance Band",
            "Avg_Final_Score": "Average Final Score (%)",
            "Avg_Study_Hours": "Average Study Hours / Day",
            "Pass_Rate": "Pass Rate (%)",
        }
    )
    for col in ["Average Final Score (%)", "Average Study Hours / Day", "Pass Rate (%)"]:
        grouped[col] = grouped[col].round(1)
    return grouped


def compare_subjects(df: pd.DataFrame) -> pd.DataFrame:
    """Compare mean, median, std, and pass rate across subject score columns."""
    present_subjects = [c for c in config.SUBJECT_COLUMNS if c in df.columns]
    rows: list[dict[str, Any]] = []
    for col in present_subjects:
        series = df[col].dropna()
        if series.empty:
            continue
        rows.append(
            {
                "Subject": config.DISPLAY_NAMES.get(col, col),
                "Students": int(series.count()),
                "Mean (%)": round(float(series.mean()), 1),
                "Median (%)": round(float(series.median()), 1),
                "Std Dev": round(float(series.std()), 1),
                "Pass Rate (%)": round(
                    float((series >= config.PASS_THRESHOLD).mean() * 100.0), 1
                ),
            }
        )
    return pd.DataFrame(rows)


def get_top_and_bottom_performers(
    df: pd.DataFrame, n: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the top `n` and bottom `n` students ordered by final score."""
    cols = [c for c in ["student_id"] + config.REQUIRED_COLUMNS if c in df.columns]
    sorted_df = df[cols].sort_values(by=config.TARGET_COLUMN, ascending=False)
    top = sorted_df.head(n).reset_index(drop=True)
    bottom = sorted_df.tail(n).sort_values(by=config.TARGET_COLUMN).reset_index(drop=True)
    return top, bottom
