"""PDF summary report and CSV prediction export utilities."""

import io
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config
from modules.analysis import add_performance_category, compute_descriptive_stats, compute_kpis

matplotlib.use("Agg")
logger = logging.getLogger(__name__)


def generate_predictions_csv(
    predictions_df: pd.DataFrame, output_path: Optional[Path] = None
) -> bytes:
    """Serialize batch predictions to UTF-8 CSV bytes and optionally save to disk."""
    csv_bytes = predictions_df.to_csv(index=False).encode("utf-8")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(csv_bytes)
        logger.info("Saved predictions CSV to %s", output_path)
    return csv_bytes


def _render_score_distribution_png(df: pd.DataFrame) -> io.BytesIO:
    """Render a clean Matplotlib histogram of final scores into a PNG buffer."""
    fig, ax = plt.subplots(figsize=(5.5, 2.8), dpi=150)
    ax.hist(
        df[config.TARGET_COLUMN].dropna(),
        bins=20,
        color=config.PALETTE["accent"],
        edgecolor="white",
    )
    ax.set_title("Distribution of Final Exam Scores", fontsize=11, color=config.PALETTE["text"])
    ax.set_xlabel("Final Score (%)", fontsize=9, color=config.PALETTE["text"])
    ax.set_ylabel("Students", fontsize=9, color=config.PALETTE["text"])
    ax.grid(axis="y", color=config.PALETTE["grid"], linestyle="-", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_category_distribution_png(df: pd.DataFrame) -> io.BytesIO:
    """Render a bar chart of student counts across performance categories."""
    categorized = add_performance_category(df)
    counts = (
        categorized["performance_category"]
        .value_counts()
        .reindex(config.CATEGORY_ORDER, fill_value=0)
    )
    bar_colors = [config.CATEGORY_COLORS[cat] for cat in counts.index]

    fig, ax = plt.subplots(figsize=(5.5, 2.8), dpi=150)
    ax.bar(counts.index, counts.values, color=bar_colors)
    ax.set_title("Performance Category Distribution", fontsize=11, color=config.PALETTE["text"])
    ax.set_ylabel("Students", fontsize=9, color=config.PALETTE["text"])
    ax.grid(axis="y", color=config.PALETTE["grid"], linestyle="-", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _styled_table(data: list[list[Any]], col_widths: Optional[list[float]] = None) -> Table:
    """Build a ReportLab table with institutional navy header styling."""
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(config.PALETTE["accent"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(config.PALETTE["border"])),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def generate_pdf_report(
    df: pd.DataFrame,
    metrics: Optional[dict[str, Any]] = None,
    data_source_label: str = "Synthetic data for demonstration",
    output_path: Optional[Path] = None,
) -> bytes:
    """Build an institutional PDF summary report and return its bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor(config.PALETTE["accent"]),
        spaceBefore=12,
        spaceAfter=6,
    )

    kpis = compute_kpis(df)
    stats_df = compute_descriptive_stats(df)
    categorized = add_performance_category(df)
    cat_counts = (
        categorized["performance_category"]
        .value_counts()
        .reindex(config.CATEGORY_ORDER, fill_value=0)
    )

    elements: list[Any] = [
        Paragraph("Student Performance Predictor - Summary Report", styles["Title"]),
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Source: {data_source_label}",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph("Key Cohort Metrics", heading_style),
        _styled_table(
            [
                ["Total Students", "Average Final Score", "Average Attendance", "Pass Rate"],
                [
                    str(kpis["total_students"]),
                    f"{kpis['avg_final_score']:.1f}%",
                    f"{kpis['avg_attendance']:.1f}%",
                    f"{kpis['pass_rate']:.1f}%",
                ],
            ]
        ),
        Spacer(1, 10),
        Paragraph("Descriptive Statistics", heading_style),
        _styled_table(
            [stats_df.columns.tolist()] + stats_df.values.tolist(),
        ),
        Spacer(1, 10),
        Paragraph("Performance Category Distribution", heading_style),
        _styled_table(
            [["Category", "Students", "Share (%)"]]
            + [
                [cat, int(cnt), f"{(cnt / max(len(df), 1)) * 100:.1f}%"]
                for cat, cnt in cat_counts.items()
            ]
        ),
        Spacer(1, 10),
    ]

    if metrics and "models" in metrics:
        model_rows = [
            ["Model", "CV R2", "CV RMSE", "Test MAE", "Test RMSE", "Test R2"]
        ] + [
            [
                m["model_name"],
                f"{m['cv_r2_mean']:.3f}",
                f"{m['cv_rmse_mean']:.2f}",
                f"{m['test_mae']:.2f}",
                f"{m['test_rmse']:.2f}",
                f"{m['test_r2']:.3f}",
            ]
            for m in metrics["models"]
        ]
        elements.append(Paragraph("Model Evaluation Summary", heading_style))
        elements.append(
            Paragraph(f"Selected best model: {metrics.get('best_model', 'N/A')}", styles["Normal"])
        )
        elements.append(Spacer(1, 4))
        elements.append(_styled_table(model_rows))
        elements.append(Spacer(1, 10))

    elements.append(Paragraph("Key Distributions", heading_style))
    elements.append(Image(_render_score_distribution_png(df), width=5.2 * inch, height=2.6 * inch))
    elements.append(Spacer(1, 6))
    elements.append(Image(_render_category_distribution_png(df), width=5.2 * inch, height=2.6 * inch))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(f"Note: {config.ETHICS_DISCLAIMER}", styles["Italic"]))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
        logger.info("Saved PDF report to %s", output_path)
    return pdf_bytes
