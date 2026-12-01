"""Generate synthetic student performance data and optionally map the UCI dataset."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _inject_missing_values(
    df: pd.DataFrame, columns: list[str], rate: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Randomly set approximately `rate` fraction of cells in `columns` to NaN."""
    result = df.copy()
    for col in columns:
        mask = rng.random(len(result)) < rate
        result.loc[mask, col] = np.nan
    return result


def generate_synthetic_students(
    n_students: int = config.N_STUDENTS,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Create a realistic synthetic dataset of student performance records.

    A latent ability factor drives correlated academic behaviors with
    independent noise so pairwise feature correlations stay realistic (~0.4-0.7).
    Subject scores derive from ability plus subject-specific noise rather than
    from `final_score`, preventing target leakage during subject analysis.
    """
    rng = np.random.default_rng(random_state)
    n_unique = max(1, n_students - max(1, int(n_students * 0.01)))
    n_duplicates = n_students - n_unique

    ability = rng.normal(0.0, 1.0, size=n_unique)

    attendance = np.clip(
        76.0 + 9.0 * ability + rng.normal(0.0, 8.5, size=n_unique), 35.0, 100.0
    )
    study_hours = np.clip(
        3.6 + 1.2 * ability + rng.normal(0.0, 1.2, size=n_unique), 0.5, 10.0
    )
    assignment_avg = np.clip(
        68.0 + 10.5 * ability + rng.normal(0.0, 9.5, size=n_unique), 25.0, 100.0
    )
    previous_score = np.clip(
        65.0 + 11.5 * ability + rng.normal(0.0, 10.0, size=n_unique), 20.0, 100.0
    )

    # Combine features with mild nonlinearity in study_hours plus Gaussian noise.
    raw_final = (
        0.26 * attendance
        + 3.2 * np.power(study_hours, 0.9)
        + 0.32 * assignment_avg
        + 0.36 * previous_score
        - 6.0
        + rng.normal(0.0, 5.8, size=n_unique)
    )

    # Inject ~2% outliers to simulate unexpected exam day highs or lows.
    outlier_mask = rng.random(n_unique) < 0.02
    outlier_shifts = rng.choice([-18.0, 18.0], size=n_unique)
    raw_final = np.where(outlier_mask, raw_final + outlier_shifts, raw_final)
    final_score = np.clip(raw_final, 0.0, 100.0)

    # Subject scores reflect latent ability + subject-specific aptitude noise.
    math_score = np.clip(
        66.0 + 10.0 * ability + rng.normal(0.0, 9.5, size=n_unique), 15.0, 100.0
    )
    science_score = np.clip(
        69.0 + 9.5 * ability + rng.normal(0.0, 9.0, size=n_unique), 15.0, 100.0
    )
    computer_score = np.clip(
        73.0 + 9.0 * ability + rng.normal(0.0, 8.5, size=n_unique), 20.0, 100.0
    )
    english_score = np.clip(
        71.0 + 8.0 * ability + rng.normal(0.0, 9.5, size=n_unique), 20.0, 100.0
    )

    df = pd.DataFrame(
        {
            "student_id": [f"STU{1001 + i}" for i in range(n_unique)],
            "attendance": np.round(attendance, 1),
            "study_hours": np.round(study_hours, 2),
            "assignment_avg": np.round(assignment_avg, 1),
            "previous_score": np.round(previous_score, 1),
            "final_score": np.round(final_score, 1),
            "math_score": np.round(math_score, 1),
            "science_score": np.round(science_score, 1),
            "computer_score": np.round(computer_score, 1),
            "english_score": np.round(english_score, 1),
        }
    )

    numeric_cols = config.ALL_NUMERIC_COLUMNS
    df = _inject_missing_values(df, numeric_cols, rate=0.01, rng=rng)

    if n_duplicates > 0:
        dup_indices = rng.choice(len(df), size=n_duplicates, replace=False)
        df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)

    return df


def load_uci_dataset(
    raw_csv_path: Path,
    output_path: Path = config.UCI_DATA_PATH,
) -> pd.DataFrame:
    """Map UCI Student Performance (student-mat.csv) to project schema.

    Column mapping note:
      - UCI uses semicolon-delimited CSV and 0-20 grading (G1, G2, G3).
      - `absences` (assumed out of ~93 classes) -> `attendance` (%)
      - `studytime` (1..4 ordinal buckets) -> approximate daily `study_hours`
      - `G1` * 5 -> `previous_score` (0-100)
      - `G2` * 5 -> `assignment_avg` (0-100)
      - `G3` * 5 -> `final_score` (0-100)
    """
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"UCI dataset not found at: {raw_csv_path}")

    raw = pd.read_csv(raw_csv_path, sep=";")
    if raw.empty:
        raise ValueError("UCI dataset file is empty.")

    study_map = {1: 1.0, 2: 2.5, 3: 4.5, 4: 6.5}
    mapped = pd.DataFrame(
        {
            "student_id": [f"UCI{1001 + i}" for i in range(len(raw))],
            "attendance": np.clip(100.0 - (raw["absences"] / 93.0) * 100.0, 0.0, 100.0).round(1),
            "study_hours": raw["studytime"].map(study_map).fillna(2.5),
            "assignment_avg": np.clip(raw["G2"] * 5.0, 0.0, 100.0).round(1),
            "previous_score": np.clip(raw["G1"] * 5.0, 0.0, 100.0).round(1),
            "final_score": np.clip(raw["G3"] * 5.0, 0.0, 100.0).round(1),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(output_path, index=False)
    logger.info("Saved mapped UCI dataset (%d rows) to %s", len(mapped), output_path)
    return mapped


def main() -> None:
    """Generate and save the synthetic student dataset."""
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_students()
    df.to_csv(config.SYNTHETIC_DATA_PATH, index=False)
    logger.info(
        "Generated %d student records at %s", len(df), config.SYNTHETIC_DATA_PATH
    )


if __name__ == "__main__":
    main()
