"""Data generation and cleaning pipeline for Student Performance Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "attendance_pct",
    "previous_exam_marks",
    "internal_assessment",
    "assignment_marks",
    "study_hours",
]
TARGET_COLUMN = "final_exam_score"
LEVEL_COLUMN = "performance_level"

COLUMN_LABELS = {
    "attendance_pct": "Attendance (%)",
    "previous_exam_marks": "Previous Exam Marks",
    "internal_assessment": "Internal Assessment",
    "assignment_marks": "Assignment Marks",
    "study_hours": "Study Hours / Day",
    "final_exam_score": "Final Exam Score",
    "performance_level": "Performance Level",
}


def assign_performance_level(score: float) -> str:
    """Map a numeric final exam score (0-100) to a performance category."""
    if score < 45:
        return "Needs Improvement"
    if score < 65:
        return "Average"
    if score < 80:
        return "Good"
    return "Excellent"


def generate_raw_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic student academic dataset with intentional quality issues."""
    rng = np.random.default_rng(seed)

    study_hours = np.round(np.clip(rng.normal(4.5, 2.0, n_samples), 0.5, 10.0), 1)
    attendance_pct = np.round(
        np.clip(62.0 + 3.2 * study_hours + rng.normal(0, 10.0, n_samples), 35.0, 100.0), 1
    )
    previous_exam_marks = np.round(
        np.clip(42.0 + 0.30 * attendance_pct + 2.0 * study_hours + rng.normal(0, 9.0, n_samples), 25.0, 99.0),
        1,
    )
    internal_assessment = np.round(
        np.clip(
            0.45 * previous_exam_marks + 0.35 * attendance_pct + 1.8 * study_hours + rng.normal(0, 6.0, n_samples),
            20.0,
            100.0,
        ),
        1,
    )
    assignment_marks = np.round(
        np.clip(
            30.0 + 0.35 * attendance_pct + 3.0 * study_hours + 0.25 * previous_exam_marks + rng.normal(0, 7.0, n_samples),
            25.0,
            100.0,
        ),
        1,
    )

    final_exam_score = np.round(
        np.clip(
            0.22 * attendance_pct
            + 0.28 * previous_exam_marks
            + 0.25 * internal_assessment
            + 0.15 * assignment_marks
            + 1.6 * study_hours
            + rng.normal(0, 3.8, n_samples),
            15.0,
            100.0,
        ),
        1,
    )

    df = pd.DataFrame(
        {
            "student_id": [f"STU{i:04d}" for i in range(1, n_samples + 1)],
            "attendance_pct": attendance_pct,
            "previous_exam_marks": previous_exam_marks,
            "internal_assessment": internal_assessment,
            "assignment_marks": assignment_marks,
            "study_hours": study_hours,
            "final_exam_score": final_exam_score,
        }
    )

    # Inject realistic missing values (~3-4% per feature)
    for col in FEATURE_COLUMNS:
        missing_idx = rng.choice(df.index, size=max(5, int(0.03 * n_samples)), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Inject a few out-of-range values
    df.loc[rng.choice(df.index, size=3, replace=False), "attendance_pct"] = 108.0
    df.loc[rng.choice(df.index, size=2, replace=False), "assignment_marks"] = -5.0

    # Inject duplicate rows
    dup_rows = df.sample(n=max(15, int(0.02 * n_samples)), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean student academic dataset: deduplicate, cap outliers, impute missing values."""
    cleaned = df.copy()
    raw_rows = len(cleaned)
    missing_before = int(cleaned[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum())

    # 1. Remove exact or student_id duplicates
    if "student_id" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first")
    else:
        cleaned = cleaned.drop_duplicates(keep="first")
    duplicates_removed = raw_rows - len(cleaned)

    # 2. Drop rows where target itself is missing
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    # 3. Cap out-of-range values
    score_cols = ["attendance_pct", "previous_exam_marks", "internal_assessment", "assignment_marks", "final_exam_score"]
    outliers_capped = 0
    for col in score_cols:
        if col in cleaned.columns:
            outliers_capped += int(((cleaned[col] < 0) | (cleaned[col] > 100)).sum())
            cleaned[col] = cleaned[col].clip(0.0, 100.0)

    if "study_hours" in cleaned.columns:
        outliers_capped += int(((cleaned["study_hours"] < 0) | (cleaned["study_hours"] > 16)).sum())
        cleaned["study_hours"] = cleaned["study_hours"].clip(0.0, 16.0)

    # 4. Impute missing feature values with column median
    missing_imputed = 0
    for col in FEATURE_COLUMNS:
        if col in cleaned.columns:
            col_missing = int(cleaned[col].isna().sum())
            if col_missing > 0:
                cleaned[col] = cleaned[col].fillna(round(float(cleaned[col].median()), 1))
                missing_imputed += col_missing

    # 5. Derive performance level
    cleaned[LEVEL_COLUMN] = cleaned[TARGET_COLUMN].apply(assign_performance_level)

    report = {
        "raw_rows": raw_rows,
        "clean_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "missing_imputed": missing_imputed,
        "outliers_capped": outliers_capped,
    }
    return cleaned, report


def prepare_and_save_datasets(data_dir: Path | str = "data") -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate raw dataset, clean it, and persist both CSVs to data_dir."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    raw_df = generate_raw_dataset()
    clean_df, report = clean_dataset(raw_df)

    raw_df.to_csv(data_path / "raw_student_performance.csv", index=False)
    clean_df.to_csv(data_path / "cleaned_student_performance.csv", index=False)
    return raw_df, clean_df, report


if __name__ == "__main__":
    _, cleaned, summary = prepare_and_save_datasets()
    print("Dataset prepared successfully:", summary)
    print(cleaned.head())
