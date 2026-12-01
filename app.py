"""Streamlit dashboard for the Student Performance Predictor."""

from typing import Any

import pandas as pd
import streamlit as st

import config
from modules.analysis import (
    add_performance_category,
    analyze_attendance_bands,
    compare_subjects,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_kpis,
    get_top_and_bottom_performers,
)
from modules.data_cleaning import clean_student_data
from modules.data_loader import (
    DataFileNotFoundError,
    DataValidationError,
    EmptyDatasetError,
    load_csv,
    validate_dataframe,
)
from modules.prediction import load_metrics, load_model, predict_batch, predict_student_score
from modules.report import generate_pdf_report, generate_predictions_csv
from modules.visualization import (
    plot_attendance_band_bar,
    plot_attendance_vs_score,
    plot_category_boxplot,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_score_histogram,
    plot_study_hours_vs_score,
    plot_subject_comparison,
)

st.set_page_config(page_title="Student Performance Predictor", layout="wide")


def _inject_custom_css() -> None:
    """Apply minimal institutional styling for metric cards and clean spacing."""
    st.markdown(
        f"""
        <style>
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        .stAppDeployButton {{display: none;}}
        html, body, [class*="css"] {{
            font-family: 'Inter', 'Segoe UI', sans-serif;
            color: {config.PALETTE["text"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 1rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.55rem;
        }}
        section[data-testid="stSidebar"] hr {{
            margin: 0.5rem 0;
        }}
        section[data-testid="stSidebar"] h3 {{
            margin-top: 0.15rem;
            margin-bottom: 0.2rem;
            padding-top: 0;
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {config.PALETTE["muted_text"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 3px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            width: 100%;
            padding: 8px 12px;
            border-radius: 4px;
            border-left: 3px solid transparent;
            margin: 0;
            cursor: pointer;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: {config.PALETTE["border"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {config.PALETTE["accent_muted"]};
            border-left: 3px solid {config.PALETTE["accent"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: {config.PALETTE["accent"]};
            font-weight: 600;
        }}
        div[data-testid="stMetric"] {{
            background-color: {config.PALETTE["background"]};
            border: 1px solid {config.PALETTE["border"]};
            border-radius: 4px;
            padding: 14px 16px;
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetricLabel"] p {{
            color: {config.PALETTE["muted_text"]} !important;
            font-size: 0.875rem !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {config.PALETTE["text"]} !important;
        }}
        .result-card {{
            background-color: {config.PALETTE["surface"]};
            border: 1px solid {config.PALETTE["border"]};
            border-left: 4px solid {config.PALETTE["accent"]};
            border-radius: 4px;
            padding: 16px 20px;
            margin-top: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _load_default_dataset() -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Load and clean the default synthetic (or optional UCI) dataset."""
    if config.SYNTHETIC_DATA_PATH.exists():
        raw_df = load_csv(config.SYNTHETIC_DATA_PATH)
        source_label = "Synthetic data for demonstration"
    elif config.UCI_DATA_PATH.exists():
        raw_df = load_csv(config.UCI_DATA_PATH)
        source_label = "UCI Student Performance dataset"
    else:
        raise DataFileNotFoundError(
            "No dataset found. Run generate_data.py to create synthetic_students.csv."
        )
    validate_dataframe(raw_df)
    cleaned_df, report = clean_student_data(raw_df)
    return add_performance_category(cleaned_df), report, source_label


@st.cache_resource
def _get_model_and_metrics() -> tuple[Any, dict[str, Any]]:
    """Load the persisted ML pipeline and evaluation metrics once per session."""
    return load_model(), load_metrics()


def _format_display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to readable labels and round numerics to 1 decimal."""
    renamed = df.rename(columns=config.DISPLAY_NAMES)
    numeric_cols = renamed.select_dtypes(include="number").columns
    renamed[numeric_cols] = renamed[numeric_cols].round(1)
    return renamed


def _render_kpi_row(df: pd.DataFrame) -> None:
    """Render the four top-level KPI metric cards."""
    kpis = compute_kpis(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total students", f"{kpis['total_students']}")
    c2.metric("Average final score", f"{kpis['avg_final_score']:.1f}%")
    c3.metric("Average attendance", f"{kpis['avg_attendance']:.1f}%")
    c4.metric("Pass rate", f"{kpis['pass_rate']:.1f}%")


def _render_overview(df: pd.DataFrame) -> None:
    """Overview page: KPI row, 2-column chart grid, and summary table."""
    st.header("Overview")
    _render_kpi_row(df)
    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_score_histogram(df), width="stretch")
    with col2:
        st.plotly_chart(plot_category_boxplot(df), width="stretch")

    st.subheader("Descriptive statistics")
    stats_df = compute_descriptive_stats(df)
    st.dataframe(stats_df, width="stretch", hide_index=True)


def _render_data_explorer(df: pd.DataFrame, cleaning_report: dict[str, Any]) -> None:
    """Data Explorer page: cleaning summary, correlation matrix, and records."""
    st.header("Data Explorer")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Initial rows", cleaning_report["initial_rows"])
    c2.metric("Duplicates removed", cleaning_report["duplicates_removed"])
    c3.metric("Values imputed", cleaning_report["total_missing_imputed"])
    c4.metric("IQR outliers flagged", cleaning_report["outliers_flagged"])

    col1, col2 = st.columns(2)
    with col1:
        corr_df = compute_correlation_matrix(df)
        st.plotly_chart(plot_correlation_heatmap(corr_df), width="stretch")
    with col2:
        st.subheader("Top performers")
        top_df, _ = get_top_and_bottom_performers(df, n=5)
        st.dataframe(_format_display_table(top_df), width="stretch", hide_index=True)

    st.subheader("Cleaned student records")
    display_df = _format_display_table(df.drop(columns=["is_outlier"], errors="ignore"))
    st.dataframe(display_df, width="stretch", hide_index=True)


def _render_attendance_and_study(df: pd.DataFrame) -> None:
    """Attendance and Study Analysis page."""
    st.header("Attendance and Study Analysis")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_attendance_vs_score(df), width="stretch")
    with col2:
        st.plotly_chart(plot_study_hours_vs_score(df), width="stretch")

    band_df = analyze_attendance_bands(df)
    st.plotly_chart(plot_attendance_band_bar(band_df), width="stretch")

    st.subheader("Attendance band summary")
    st.dataframe(band_df, width="stretch", hide_index=True)


def _render_subject_analysis(df: pd.DataFrame) -> None:
    """Subject Analysis page comparing subject scores independently of final_score."""
    st.header("Subject Analysis")
    subject_df = compare_subjects(df)
    if subject_df.empty:
        st.info("No subject score columns are present in the loaded dataset.")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_subject_comparison(subject_df), width="stretch")
    with col2:
        st.subheader("Subject performance table")
        st.dataframe(subject_df, width="stretch", hide_index=True)


def _render_predict_marks(model: Any, metrics: dict[str, Any]) -> None:
    """Predict Marks page with validated sliders and an institutional result card."""
    st.header("Predict Marks")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            attendance = st.slider(
                "Attendance (%)", min_value=0.0, max_value=100.0, value=82.0, step=1.0
            )
            study_hours = st.slider(
                "Study hours per day", min_value=0.0, max_value=24.0, value=4.0, step=0.5
            )
        with col2:
            assignment_avg = st.slider(
                "Assignment average (%)", min_value=0.0, max_value=100.0, value=75.0, step=1.0
            )
            previous_score = st.slider(
                "Previous score (%)", min_value=0.0, max_value=100.0, value=72.0, step=1.0
            )
        submitted = st.form_submit_button("Calculate prediction")

    if submitted:
        result = predict_student_score(
            attendance=attendance,
            study_hours=study_hours,
            assignment_avg=assignment_avg,
            previous_score=previous_score,
            model=model,
            rmse=metrics.get("best_test_rmse"),
        )
        cat_color = config.CATEGORY_COLORS.get(result["category"], config.PALETTE["accent"])
        st.markdown(
            f"""
            <div class="result-card">
                <p style="margin:0; font-size:0.9rem; color:{config.PALETTE["muted_text"]};">
                    Predicted final score
                </p>
                <h2 style="margin:4px 0 8px 0; color:{config.PALETTE["text"]};">
                    {result["predicted_score"]:.1f}%
                </h2>
                <p style="margin:2px 0;">
                    <strong>Performance category:</strong>
                    <span style="color:{cat_color}; font-weight:600;">{result["category"]}</span>
                </p>
                <p style="margin:2px 0;">
                    <strong>Estimated range:</strong>
                    {result["range_low"]:.1f}% to {result["range_high"]:.1f}%
                    (based on test RMSE +/- {result["rmse"]:.1f})
                </p>
                <p style="margin:10px 0 0 0; font-size:0.85rem; color:{config.PALETTE["muted_text"]};">
                    {config.ETHICS_DISCLAIMER}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_model_performance(metrics: dict[str, Any]) -> None:
    """Model Performance page showing CV/test table, diagnostics, and importances."""
    st.header("Model Performance")
    st.write(f"Selected best model: **{metrics['best_model']}**")

    models_df = pd.DataFrame(metrics["models"]).rename(
        columns={
            "model_name": "Model",
            "cv_r2_mean": "5-Fold CV R2",
            "cv_rmse_mean": "5-Fold CV RMSE",
            "test_mae": "Test MAE",
            "test_mse": "Test MSE",
            "test_rmse": "Test RMSE",
            "test_r2": "Test R2",
        }
    )
    st.dataframe(models_df, width="stretch", hide_index=True)

    y_true = pd.Series(metrics["test_actual"]).to_numpy()
    y_pred = pd.Series(metrics["test_predicted"]).to_numpy()
    residuals = pd.Series(metrics["test_residuals"]).to_numpy()

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_predicted_vs_actual(y_true, y_pred), width="stretch")
    with col2:
        st.plotly_chart(plot_residuals(y_pred, residuals), width="stretch")

    st.plotly_chart(
        plot_feature_importance(metrics["feature_importance"]),
        width="stretch",
    )


@st.cache_data
def _build_cached_reports(
    df: pd.DataFrame, _model: Any, metrics: dict[str, Any], source_label: str
) -> tuple[bytes, bytes]:
    """Generate and cache PDF and CSV report bytes for the active dataset."""
    preds_df = predict_batch(df, model=_model, rmse=metrics.get("best_test_rmse"))
    csv_bytes = generate_predictions_csv(preds_df)
    pdf_bytes = generate_pdf_report(df, metrics=metrics, data_source_label=source_label)
    return pdf_bytes, csv_bytes


def _render_reports(
    df: pd.DataFrame, model: Any, metrics: dict[str, Any], source_label: str
) -> None:
    """Reports page for downloading PDF summaries and batch prediction CSVs."""
    st.header("Reports")
    st.write("Download a summary PDF report or a CSV file containing predicted scores for the active dataset.")

    pdf_bytes, csv_bytes = _build_cached_reports(df, model, metrics, source_label)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="Download PDF summary report",
            data=pdf_bytes,
            file_name="student_performance_report.pdf",
            mime="application/pdf",
        )
    with col2:
        st.download_button(
            label="Download predictions CSV",
            data=csv_bytes,
            file_name="student_predictions.csv",
            mime="text/csv",
        )


def main() -> None:
    """Main Streamlit application entry point."""
    _inject_custom_css()
    st.title("Student Performance Predictor")

    with st.sidebar:
        st.subheader("Navigation")
        page = st.radio(
            "Select page",
            [
                "Overview",
                "Data Explorer",
                "Attendance and Study Analysis",
                "Subject Analysis",
                "Predict Marks",
                "Model Performance",
                "Reports",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.subheader("Filters")
        att_range = st.slider(
            "Attendance range (%)",
            min_value=0.0,
            max_value=100.0,
            value=(0.0, 100.0),
            step=1.0,
        )
        study_range = st.slider(
            "Study hours per day",
            min_value=0.0,
            max_value=24.0,
            value=(0.0, 24.0),
            step=0.5,
        )
        st.divider()
        st.subheader("Dataset")
        uploaded = st.file_uploader("Upload student CSV", type=["csv"])

    try:
        if uploaded is not None:
            raw_df = load_csv(uploaded)
            validate_dataframe(raw_df)
            cleaned_df, cleaning_report = clean_student_data(raw_df)
            active_df = add_performance_category(cleaned_df)
            source_label = "Uploaded CSV dataset"
        else:
            active_df, cleaning_report, source_label = _load_default_dataset()
    except (DataFileNotFoundError, EmptyDatasetError, DataValidationError) as exc:
        st.error(f"Dataset error: {exc}")
        return

    try:
        model, metrics = _get_model_and_metrics()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    filtered_df = active_df[
        active_df["attendance"].between(att_range[0], att_range[1])
        & active_df["study_hours"].between(study_range[0], study_range[1])
    ]
    with st.sidebar:
        st.caption(f"Active cohort: {len(filtered_df)} of {len(active_df)} students")
    if filtered_df.empty and page not in ("Predict Marks", "Model Performance"):
        st.warning("No student records match the selected sidebar filters.")
        return

    if page == "Overview":
        _render_overview(filtered_df)
    elif page == "Data Explorer":
        _render_data_explorer(filtered_df, cleaning_report)
    elif page == "Attendance and Study Analysis":
        _render_attendance_and_study(filtered_df)
    elif page == "Subject Analysis":
        _render_subject_analysis(filtered_df)
    elif page == "Predict Marks":
        _render_predict_marks(model, metrics)
    elif page == "Model Performance":
        _render_model_performance(metrics)
    elif page == "Reports":
        _render_reports(filtered_df, model, metrics, source_label)

    st.divider()
    st.caption(f"Data source: {source_label}. {config.ETHICS_DISCLAIMER}")


if __name__ == "__main__":
    main()
