"""Unit tests for data cleaning and model training pipeline."""

import tempfile
import unittest
from pathlib import Path

from src.data_pipeline import FEATURE_COLUMNS, TARGET_COLUMN, clean_dataset, generate_raw_dataset
from src.train import train_and_evaluate


class TestStudentPerformancePipeline(unittest.TestCase):
    def test_clean_dataset_removes_duplicates_and_missing(self) -> None:
        raw_df = generate_raw_dataset(n_samples=120, seed=7)
        self.assertGreater(raw_df.isna().sum().sum(), 0)
        self.assertGreater(raw_df.duplicated(subset=["student_id"]).sum(), 0)

        cleaned_df, report = clean_dataset(raw_df)
        self.assertEqual(cleaned_df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum(), 0)
        self.assertEqual(cleaned_df.duplicated(subset=["student_id"]).sum(), 0)
        self.assertGreater(report["duplicates_removed"], 0)
        self.assertGreater(report["missing_imputed"], 0)
        self.assertTrue((cleaned_df["attendance_pct"] <= 100.0).all())
        self.assertTrue((cleaned_df["assignment_marks"] >= 0.0).all())

    def test_train_and_evaluate_creates_models_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metrics = train_and_evaluate(data_dir=tmp / "data", models_dir=tmp / "models")
            self.assertIn("Decision Tree", metrics["regression"])
            self.assertIn("Random Forest", metrics["regression"])
            self.assertGreater(metrics["regression"]["Random Forest"]["r2"], 0.7)
            self.assertTrue((tmp / "models" / "random_forest_regressor.joblib").exists())
            self.assertTrue((tmp / "models" / "decision_tree_regressor.joblib").exists())
            self.assertTrue((tmp / "models" / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
