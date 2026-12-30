## Student Performance AI

An AI-based student performance analysis and prediction dashboard built with **Python**, **Scikit-learn** (Decision Tree & Random Forest), **Pandas**, **Matplotlib**, **Seaborn**, and **Streamlit**.

---

## Quick Start

### 1. Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Run the UI
```bash
.venv/bin/streamlit run app.py
```
Open **`http://localhost:8501`** in your browser. Press **`Ctrl + C`** in the terminal to stop.

---

> **New to the project?** Read the **[Simple Visual Guide with Diagrams (GUIDE.md)](./GUIDE.md)** for a beginner-friendly walkthrough of what the project does and what every tab in the UI shows.

## How It Works (Code & Architecture)

| Component | File / Folder | What It Does |
| :--- | :--- | :--- |
| **Data Pipeline** | [`src/data_pipeline.py`](src/data_pipeline.py) | Generates `2,040` raw student records (with intentional missing values, duplicates, and out-of-range entries) and runs `clean_dataset()` to deduplicate, clip outliers, median-impute missing values, and assign `performance_level` (`2,000` clean rows). |
| **Model Training** | [`src/train.py`](src/train.py) | Splits clean data (`1,600` train / `400` test), trains **Decision Tree** and **Random Forest** regressors (`final_exam_score`) and classifiers (`performance_level`), computes `R²`, `MAE`, `RMSE`, accuracy, and feature importances, and saves artifacts to `models/`. |
| **Web Dashboard** | [`app.py`](app.py) | Mobile-responsive 4-tab Streamlit app: **1. Data & Cleaning**, **2. Visual Analysis (Charts)**, **3. AI Accuracy & Proof**, and **4. Live Score Predictor** (interactive sliders + drag-and-drop batch CSV prediction). |
| **Saved Datasets** | `data/` | `raw_student_performance.csv` (`2,040` rows), `cleaned_student_performance.csv` (`2,000` rows), and `sample_batch_students.csv` (`50` unlabeled students for batch prediction demos). |
| **Saved Models** | `models/` | Serialized `.joblib` Decision Tree & Random Forest models and `metrics.json`. |
| **Notebook & Tests** | [`notebook.ipynb`](notebook.ipynb), [`tests/test_pipeline.py`](tests/test_pipeline.py) | Step-by-step EDA/training notebook and automated unit tests for data cleaning and model training. |

### Re-train Models & Run Tests
```bash
.venv/bin/python -m src.train
.venv/bin/python -m unittest discover -s tests -v
```
