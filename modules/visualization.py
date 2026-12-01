"""Institutional Plotly chart builders with consistent styling."""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config


def _apply_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    show_legend: bool = False,
) -> go.Figure:
    """Apply uniform typography, white background, and subtle gridlines."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=config.PALETTE["text"])),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=config.PALETTE["text"]),
        plot_bgcolor=config.PALETTE["background"],
        paper_bgcolor=config.PALETTE["background"],
        margin=dict(l=56, r=24, t=48, b=56),
        showlegend=show_legend,
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(color=config.PALETTE["text"], size=12)),
            tickfont=dict(color=config.PALETTE["text"], size=11),
            gridcolor=config.PALETTE["grid"],
            linecolor=config.PALETTE["border"],
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(color=config.PALETTE["text"], size=12)),
            tickfont=dict(color=config.PALETTE["text"], size=11),
            gridcolor=config.PALETTE["grid"],
            linecolor=config.PALETTE["border"],
            zeroline=False,
        ),
    )
    return fig


def _add_ols_trendline(
    fig: go.Figure, x: pd.Series, y: pd.Series
) -> go.Figure:
    """Overlay a simple linear OLS trendline without requiring statsmodels."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2:
        return fig
    slope, intercept = np.polyfit(valid["x"], valid["y"], 1)
    x_line = np.linspace(float(valid["x"].min()), float(valid["x"].max()), 100)
    y_line = slope * x_line + intercept
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name="Trendline",
            line=dict(color=config.PALETTE["text"], width=2, dash="dash"),
        )
    )
    return fig


def plot_attendance_vs_score(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of attendance percentage against final exam score."""
    fig = px.scatter(
        df,
        x="attendance",
        y=config.TARGET_COLUMN,
        opacity=0.65,
        color_discrete_sequence=[config.PALETTE["accent"]],
    )
    fig = _add_ols_trendline(fig, df["attendance"], df[config.TARGET_COLUMN])
    return _apply_layout(
        fig,
        title="Final score versus attendance",
        xaxis_title="Attendance (%)",
        yaxis_title="Final Score (%)",
        show_legend=False,
    )


def plot_study_hours_vs_score(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of daily study hours against final exam score."""
    fig = px.scatter(
        df,
        x="study_hours",
        y=config.TARGET_COLUMN,
        opacity=0.65,
        color_discrete_sequence=[config.PALETTE["accent_light"]],
    )
    fig = _add_ols_trendline(fig, df["study_hours"], df[config.TARGET_COLUMN])
    return _apply_layout(
        fig,
        title="Final score versus daily study hours",
        xaxis_title="Study Hours per Day (hrs)",
        yaxis_title="Final Score (%)",
        show_legend=False,
    )


def plot_score_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram showing the distribution of final exam scores."""
    fig = px.histogram(
        df,
        x=config.TARGET_COLUMN,
        nbins=20,
        color_discrete_sequence=[config.PALETTE["accent"]],
    )
    fig.update_traces(marker_line_color=config.PALETTE["background"], marker_line_width=1)
    return _apply_layout(
        fig,
        title="Distribution of final exam scores",
        xaxis_title="Final Score (%)",
        yaxis_title="Number of Students",
        show_legend=False,
    )


def plot_subject_comparison(subject_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing mean scores across subjects."""
    fig = px.bar(
        subject_df,
        x="Subject",
        y="Mean (%)",
        text="Mean (%)",
        color_discrete_sequence=[config.PALETTE["accent"]],
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_yaxes(range=[0, 105])
    return _apply_layout(
        fig,
        title="Average score by subject",
        xaxis_title="Subject",
        yaxis_title="Mean Score (%)",
        show_legend=False,
    )


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Annotated correlation heatmap using a single navy color scale."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale=["#F8FAFC", "#8FB3D9", "#1F4E79"],
        zmin=0.0,
        zmax=1.0,
        aspect="auto",
    )
    fig = _apply_layout(
        fig,
        title="Feature correlation matrix (Pearson r)",
        xaxis_title="",
        yaxis_title="",
        show_legend=False,
    )
    fig.update_xaxes(side="bottom")
    return fig


def plot_category_boxplot(df: pd.DataFrame) -> go.Figure:
    """Box plot of final scores grouped by performance category."""
    fig = px.box(
        df,
        x="performance_category",
        y=config.TARGET_COLUMN,
        color="performance_category",
        category_orders={"performance_category": config.CATEGORY_ORDER},
        color_discrete_map=config.CATEGORY_COLORS,
    )
    return _apply_layout(
        fig,
        title="Final score spread by performance category",
        xaxis_title="Performance Category",
        yaxis_title="Final Score (%)",
        show_legend=False,
    )


def plot_attendance_band_bar(band_df: pd.DataFrame) -> go.Figure:
    """Bar chart of average final score across attendance bands."""
    fig = px.bar(
        band_df,
        x="Attendance Band",
        y="Average Final Score (%)",
        text="Average Final Score (%)",
        color_discrete_sequence=[config.PALETTE["accent"]],
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_yaxes(range=[0, 105])
    return _apply_layout(
        fig,
        title="Final score by attendance band",
        xaxis_title="Attendance Band",
        yaxis_title="Average Final Score (%)",
        show_legend=False,
    )


def plot_predicted_vs_actual(
    y_true: np.ndarray, y_pred: np.ndarray
) -> go.Figure:
    """Scatter plot comparing actual test scores against model predictions."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Test Samples",
            marker=dict(color=config.PALETTE["accent"], opacity=0.65, size=7),
        )
    )
    min_val = float(min(np.min(y_true), np.min(y_pred)))
    max_val = float(max(np.max(y_true), np.max(y_pred)))
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Fit",
            line=dict(color=config.PALETTE["text"], dash="dash", width=2),
        )
    )
    return _apply_layout(
        fig,
        title="Predicted versus actual final scores (test set)",
        xaxis_title="Actual Final Score (%)",
        yaxis_title="Predicted Final Score (%)",
        show_legend=True,
    )


def plot_residuals(y_pred: np.ndarray, residuals: np.ndarray) -> go.Figure:
    """Residual plot showing prediction errors across fitted values."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            marker=dict(color=config.PALETTE["accent_light"], opacity=0.65, size=7),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=config.PALETTE["text"])
    return _apply_layout(
        fig,
        title="Model residuals versus predicted score",
        xaxis_title="Predicted Final Score (%)",
        yaxis_title="Residual (Actual - Predicted)",
        show_legend=False,
    )


def plot_feature_importance(
    importances: dict[str, float], title: str = "Feature importance"
) -> go.Figure:
    """Horizontal bar chart of normalized feature importances."""
    items = sorted(importances.items(), key=lambda kv: kv[1])
    labels = [config.DISPLAY_NAMES.get(k, k) for k, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=config.PALETTE["accent"],
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_xaxes(range=[0, max(values) * 1.2 if values else 1.0])
    return _apply_layout(
        fig,
        title=title,
        xaxis_title="Relative Importance",
        yaxis_title="Feature",
        show_legend=False,
    )
