"""Central configuration for paths, column names, thresholds, and UI palette."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
DATASET_DIR: Path = BASE_DIR / "dataset"
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
DOCS_DIR: Path = BASE_DIR / "docs"

SYNTHETIC_DATA_PATH: Path = DATASET_DIR / "synthetic_students.csv"
UCI_DATA_PATH: Path = DATASET_DIR / "uci_student_mat.csv"
MODEL_PATH: Path = MODELS_DIR / "best_model.pkl"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"

RANDOM_STATE: int = 42
N_STUDENTS: int = 1000
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5

FEATURE_COLUMNS: list[str] = [
    "attendance",
    "study_hours",
    "assignment_avg",
    "previous_score",
]
TARGET_COLUMN: str = "final_score"
SUBJECT_COLUMNS: list[str] = [
    "math_score",
    "science_score",
    "computer_score",
    "english_score",
]
REQUIRED_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]
ALL_NUMERIC_COLUMNS: list[str] = REQUIRED_COLUMNS + SUBJECT_COLUMNS

COLUMN_RANGES: dict[str, tuple[float, float]] = {
    "attendance": (0.0, 100.0),
    "study_hours": (0.0, 24.0),
    "assignment_avg": (0.0, 100.0),
    "previous_score": (0.0, 100.0),
    "final_score": (0.0, 100.0),
    "math_score": (0.0, 100.0),
    "science_score": (0.0, 100.0),
    "computer_score": (0.0, 100.0),
    "english_score": (0.0, 100.0),
}

DISPLAY_NAMES: dict[str, str] = {
    "student_id": "Student ID",
    "attendance": "Attendance (%)",
    "study_hours": "Study Hours / Day",
    "assignment_avg": "Assignment Average (%)",
    "previous_score": "Previous Score (%)",
    "final_score": "Final Score (%)",
    "math_score": "Mathematics",
    "science_score": "Science",
    "computer_score": "Computer Science",
    "english_score": "English",
    "performance_category": "Performance Category",
}

PASS_THRESHOLD: float = 50.0
CATEGORY_ORDER: list[str] = [
    "Excellent",
    "Good",
    "Average",
    "Needs Improvement",
]
CATEGORY_THRESHOLDS: dict[str, float] = {
    "Excellent": 85.0,
    "Good": 70.0,
    "Average": 50.0,
}

ATTENDANCE_BINS: list[float] = [0.0, 60.0, 75.0, 90.0, 100.0]
ATTENDANCE_LABELS: list[str] = ["Below 60%", "60-74%", "75-89%", "90-100%"]

PALETTE: dict[str, str] = {
    "accent": "#1F4E79",
    "accent_light": "#4A77A8",
    "accent_muted": "#D6E4F0",
    "text": "#1E293B",
    "muted_text": "#64748B",
    "background": "#FFFFFF",
    "surface": "#F8FAFC",
    "border": "#E2E8F0",
    "grid": "#E2E8F0",
}

CATEGORY_COLORS: dict[str, str] = {
    "Excellent": "#2E7D32",
    "Good": "#1F4E79",
    "Average": "#B45309",
    "Needs Improvement": "#B91C1C",
}

ETHICS_DISCLAIMER: str = (
    "Predictions are statistical estimates derived from synthetic or public "
    "educational data. They are not guarantees of individual student outcomes "
    "and must not be used for official grading or disciplinary decisions."
)
