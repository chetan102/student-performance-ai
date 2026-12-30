"""Model training and evaluation for Student Performance Analysis & Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.data_pipeline import (
    FEATURE_COLUMNS,
    LEVEL_COLUMN,
    TARGET_COLUMN,
    prepare_and_save_datasets,
)


def train_and_evaluate(
    data_dir: Path | str = "data",
    models_dir: Path | str = "models",
    seed: int = 42,
) -> dict[str, Any]:
    """Prepare datasets, train Decision Tree & Random Forest models, and save artifacts."""
    _, clean_df, cleaning_report = prepare_and_save_datasets(data_dir=data_dir)
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    X = clean_df[FEATURE_COLUMNS]
    y_reg = clean_df[TARGET_COLUMN]
    y_clf = clean_df[LEVEL_COLUMN]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=seed
    )

    regressors = {
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=seed),
    }

    classifiers = {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=seed),
    }

    metrics: dict[str, Any] = {
        "cleaning_report": cleaning_report,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "regression": {},
        "classification": {},
        "feature_importance": {},
    }

    for name, reg in regressors.items():
        reg.fit(X_train, y_reg_train)
        preds = reg.predict(X_test)
        metrics["regression"][name] = {
            "r2": round(float(r2_score(y_reg_test, preds)), 4),
            "mae": round(float(mean_absolute_error(y_reg_test, preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_reg_test, preds))), 2),
        }
        filename = f"{name.lower().replace(' ', '_')}_regressor.joblib"
        joblib.dump(reg, models_path / filename)

    for name, clf in classifiers.items():
        clf.fit(X_train, y_clf_train)
        preds = clf.predict(X_test)
        metrics["classification"][name] = {
            "accuracy": round(float(accuracy_score(y_clf_test, preds)), 4),
        }
        filename = f"{name.lower().replace(' ', '_')}_classifier.joblib"
        joblib.dump(clf, models_path / filename)

    rf_reg = regressors["Random Forest"]
    metrics["feature_importance"] = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, rf_reg.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    with open(models_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print("Training complete. Metrics:")
    print(json.dumps(results, indent=2))
