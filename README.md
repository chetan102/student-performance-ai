# AI-Based Student Performance Analysis and Prediction System

**Proposal:** Online Internship – Gen AI Batch 2 (Submitted by Himanshi Verma)

An end-to-end Machine Learning & Data Analytics project built with **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Scikit-learn** (Decision Tree & Random Forest), **Jupyter Notebook**, and **Streamlit**.

## Project Structure

```text
ai-performance/
├── app.py                     # Interactive Streamlit dashboard
├── notebook.ipynb             # Step-by-step EDA & model training notebook
├── requirements.txt           # Python dependencies
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py       # Dataset generation & data cleaning pipeline
│   └── train.py               # Decision Tree & Random Forest training/evaluation
├── data/
│   ├── raw_student_performance.csv
│   └── cleaned_student_performance.csv
├── models/
│   ├── decision_tree_regressor.joblib
│   ├── random_forest_regressor.joblib
│   ├── decision_tree_classifier.joblib
│   ├── random_forest_classifier.joblib
│   └── metrics.json
└── tests/
    └── test_pipeline.py       # Automated tests for cleaning & model training
```

## Quick Start & Demo

1. **Train models & prepare data (already pre-generated, or re-run):**
   ```bash
   .venv/bin/python -m src.train
   ```

2. **Launch the interactive Streamlit dashboard:**
   ```bash
   .venv/bin/streamlit run app.py
   ```
   Then open the local URL shown in the terminal (usually `http://localhost:8501`).

3. **Run automated tests:**
   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```

4. **Open Jupyter Notebook (optional):**
   ```bash
   .venv/bin/jupyter notebook notebook.ipynb
   ```

## Cleanup (After Demo)

- Downloadable `pip` wheel cache is purged during setup (`pip cache purge`).
- To remove the virtual environment after your demo, delete `.venv/`:
  ```bash
  rm -rf .venv
  ```
