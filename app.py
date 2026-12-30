"""Interactive Streamlit Dashboard for Student Performance Analysis & Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_pipeline import (
    COLUMN_LABELS,
    FEATURE_COLUMNS,
    LEVEL_COLUMN,
    TARGET_COLUMN,
    assign_performance_level,
)
from src.train import train_and_evaluate

DATA_DIR = Path("data")
MODELS_DIR = Path("models")

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

sns.set_theme(style="whitegrid", palette="deep")

st.markdown(
    """
    <style>
    @media (max-width: 768px) {
        .block-container {
            padding: 1.25rem 0.9rem 2rem 0.9rem !important;
        }
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.65rem !important;
        }
        [data-testid="stColumn"] {
            width: 100% !important;
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch;
            gap: 0.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            font-size: 0.88rem !important;
            padding: 0.45rem 0.75rem !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            height: auto !important;
            min-height: unset !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    """Ensure datasets and trained models exist, then load them."""
    metrics_file = MODELS_DIR / "metrics.json"
    raw_file = DATA_DIR / "raw_student_performance.csv"
    clean_file = DATA_DIR / "cleaned_student_performance.csv"

    if not (metrics_file.exists() and raw_file.exists() and clean_file.exists()):
        train_and_evaluate(data_dir=DATA_DIR, models_dir=MODELS_DIR)

    raw_df = pd.read_csv(raw_file)
    clean_df = pd.read_csv(clean_file)
    with open(metrics_file, encoding="utf-8") as f:
        metrics = json.load(f)

    models = {
        "Random Forest": {
            "reg": joblib.load(MODELS_DIR / "random_forest_regressor.joblib"),
            "clf": joblib.load(MODELS_DIR / "random_forest_classifier.joblib"),
        },
        "Decision Tree": {
            "reg": joblib.load(MODELS_DIR / "decision_tree_regressor.joblib"),
            "clf": joblib.load(MODELS_DIR / "decision_tree_classifier.joblib"),
        },
    }
    return raw_df, clean_df, metrics, models


def get_recommendations(
    attendance: float,
    previous: float,
    internal: float,
    assignment: float,
    study_hours: float,
) -> list[str]:
    """Generate actionable academic insights based on input factors."""
    tips = []
    if attendance < 75:
        tips.append("Increase class attendance above 75% to build stronger exam consistency.")
    if study_hours < 3.0:
        tips.append("Raise daily focused study time to at least 3–4 hours.")
    if internal < 60:
        tips.append("Prioritize internal assessment preparation—it is the #1 driver of final scores.")
    if assignment < 65:
        tips.append("Submit all assignments on time and review feedback to boost baseline marks.")
    if previous < 55:
        tips.append("Revisit foundational concepts from previous exams before tackling advanced topics.")
    if not tips:
        tips.append("Strong academic profile across all indicators. Maintain current study habits!")
    return tips


def main() -> None:
    raw_df, clean_df, metrics, models = load_assets()

    with st.sidebar:
        st.title("🎓 Project Info")
        st.caption("AI-Based Student Performance Analysis & Prediction System")
        st.divider()
        st.write(f"- **Clean Students:** {len(clean_df)}")
        st.write(f"- **Trained On:** {metrics['train_samples']} students")
        st.write(f"- **Tested On:** {metrics['test_samples']} students")
        st.write(f"- **Input Factors:** {len(FEATURE_COLUMNS)}")
        st.divider()
        st.caption("Online Internship – Gen AI Batch 2 | Himanshi Verma")

    # --- CLEAN HEADER ---
    st.title("🎓 Student Performance AI")
    st.caption(
        "Cleans student academic records, uncovers what habits drive exam scores, "
        "and predicts final results using Machine Learning."
    )

    # --- TOP KPI METRICS (BOTH MODELS SHOWN AT TOP) ---
    avg_score = clean_df[TARGET_COLUMN].mean()
    rf_acc = metrics["classification"]["Random Forest"]["accuracy"] * 100
    rf_mae = metrics["regression"]["Random Forest"]["mae"]
    dt_acc = metrics["classification"]["Decision Tree"]["accuracy"] * 100
    dt_mae = metrics["regression"]["Decision Tree"]["mae"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students Analyzed", f"{len(clean_df):,}")
    k2.metric("Average Final Score", f"{avg_score:.1f} / 100")
    k3.metric("Random Forest Accuracy", f"{rf_acc:.0f}%", delta=f"±{rf_mae} marks error")
    k4.metric("Decision Tree Accuracy", f"{dt_acc:.0f}%", delta=f"±{dt_mae} marks error")

    # --- KEY FINDINGS CARDS (SIMPLIFIED 1-GLANCE METRICS) ---
    high_study = clean_df[clean_df["study_hours"] >= 5.0][TARGET_COLUMN].mean()
    low_study = clean_df[clean_df["study_hours"] < 2.5][TARGET_COLUMN].mean()
    high_att = clean_df[clean_df["attendance_pct"] >= 75.0][TARGET_COLUMN].mean()
    low_att = clean_df[clean_df["attendance_pct"] < 75.0][TARGET_COLUMN].mean()
    high_int = clean_df[clean_df["internal_assessment"] >= 75.0][TARGET_COLUMN].mean()
    low_int = clean_df[clean_df["internal_assessment"] < 55.0][TARGET_COLUMN].mean()

    top_feature = next(iter(metrics["feature_importance"]))
    top_weight = metrics["feature_importance"][top_feature] * 100

    st.markdown(f"#### Key Findings From the {len(clean_df):,} Students")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        with st.container(border=True, height=195):
            st.metric("#1 Score Driver", COLUMN_LABELS[top_feature], f"{top_weight:.0f}% of AI decision")
            st.caption("Internal marks influence the final exam score most.")
    with f2:
        with st.container(border=True, height=195):
            st.metric("75+ Internal Marks", f"{high_int:.1f} avg", f"+{high_int - low_int:.1f} vs <55 ({low_int:.1f})")
            st.caption(f"75+ internals avg {high_int:.1f} in finals, vs {low_int:.1f} under 55.")
    with f3:
        with st.container(border=True, height=195):
            st.metric("5+ Study Hours/Day", f"{high_study:.1f} avg", f"+{high_study - low_study:.1f} vs <2.5h ({low_study:.1f})")
            st.caption(f"5+ hrs/day averages {high_study:.1f} in finals, vs {low_study:.1f} under 2.5h.")
    with f4:
        with st.container(border=True, height=195):
            st.metric("75%+ Attendance", f"{high_att:.1f} avg", f"+{high_att - low_att:.1f} vs <75% ({low_att:.1f})")
            st.caption(f"75%+ attendance averages {high_att:.1f} in finals, vs {low_att:.1f} below 75%.")

    st.divider()

    tab_data, tab_eda, tab_models, tab_predict = st.tabs(
        [
            "1. Data & Cleaning",
            "2. Visual Analysis (Charts)",
            "3. AI Accuracy & Proof",
            "4. Live Score Predictor",
        ]
    )

    # --- TAB 1: DATA & CLEANING ---
    with tab_data:
        st.subheader("Step 1: Cleaning the Raw Student Spreadsheet")
        st.write(
            "Real school data has blank cells, duplicate rows, and typos. "
            "Below is what was fixed automatically before training the AI:"
        )
        report = metrics["cleaning_report"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows Loaded", report["raw_rows"])
        c2.metric("Duplicate Rows Removed", report["duplicates_removed"])
        c3.metric("Blank Values Filled", report["missing_imputed"])
        c4.metric("Invalid Numbers Fixed", report["outliers_capped"])

        cleaned_label = f"Cleaned Data ({len(clean_df):,} Students)"
        raw_label = f"Raw Data Before Cleaning ({len(raw_df):,} Rows)"
        col_f1, col_f2 = st.columns([1.2, 1])
        with col_f1:
            view_choice = st.radio(
                "Which table do you want to view?",
                options=[cleaned_label, raw_label],
                horizontal=True,
            )
        with col_f2:
            level_filter = st.selectbox(
                "Filter by Performance Level (Cleaned Data)",
                options=["All", "Excellent", "Good", "Average", "Needs Improvement"],
            )

        if view_choice.startswith("Cleaned"):
            display_df = clean_df.copy()
            if level_filter != "All":
                display_df = display_df[display_df[LEVEL_COLUMN] == level_filter]
            st.caption(f"Showing **{len(display_df)}** of {len(clean_df)} cleaned student records.")
        else:
            display_df = raw_df.copy()
            st.caption(f"Showing all **{len(display_df)}** raw rows (notice blank cells and duplicates at the bottom).")

        st.dataframe(display_df, width="stretch", height=400)

        with st.expander(f"View Statistical Summary (Min, Max, Average for all {len(clean_df):,} students)"):
            summary_df = clean_df[FEATURE_COLUMNS + [TARGET_COLUMN]].rename(columns=COLUMN_LABELS).describe().round(2)
            st.dataframe(summary_df, width="stretch")

    # --- TAB 2: EXPLORATORY DATA ANALYSIS ---
    with tab_eda:
        st.subheader("Step 2: Visual Patterns in Student Performance")
        st.write("These charts show how each student habit relates to their Final Exam Score.")

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**1. Which Factors Move Together? (Correlation)**")
            fig_corr, ax_corr = plt.subplots(figsize=(6.5, 5))
            corr_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
            corr_matrix = clean_df[corr_cols].rename(columns=COLUMN_LABELS).corr()
            sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax_corr, linewidths=0.5)
            ax_corr.set_title("1.00 = Perfect Match, 0.00 = No Link")
            plt.tight_layout()
            st.pyplot(fig_corr)
            plt.close(fig_corr)
            st.caption("Higher numbers in the bottom row mean stronger impact on the Final Exam Score.")

        with col_right:
            st.markdown("**2. How Many Students Are in Each Grade Group?**")
            fig_dist, ax_dist = plt.subplots(figsize=(6.5, 5))
            order = ["Needs Improvement", "Average", "Good", "Excellent"]
            sns.countplot(data=clean_df, x=LEVEL_COLUMN, order=order, hue=LEVEL_COLUMN, legend=False, ax=ax_dist)
            ax_dist.set_xlabel("Performance Level")
            ax_dist.set_ylabel("Number of Students")
            ax_dist.set_title("Student Count by Performance Level")
            plt.tight_layout()
            st.pyplot(fig_dist)
            plt.close(fig_dist)
            counts = clean_df[LEVEL_COLUMN].value_counts()
            st.caption(
                f"Excellent: {counts.get('Excellent', 0)} | Good: {counts.get('Good', 0)} | "
                f"Average: {counts.get('Average', 0)} | Needs Improvement: {counts.get('Needs Improvement', 0)}"
            )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**3. Study Hours vs. Final Exam Score**")
            fig_sh, ax_sh = plt.subplots(figsize=(6.5, 4.5))
            sns.regplot(
                data=clean_df,
                x="study_hours",
                y=TARGET_COLUMN,
                scatter_kws={"alpha": 0.5},
                line_kws={"color": "#d62728"},
                ax=ax_sh,
            )
            ax_sh.set_xlabel("Study Hours / Day")
            ax_sh.set_ylabel("Final Exam Score")
            plt.tight_layout()
            st.pyplot(fig_sh)
            plt.close(fig_sh)
            st.caption("The red trend line slopes upward: more daily study hours clearly leads to higher scores.")

        with col_s2:
            st.markdown("**4. Attendance (%) vs. Final Exam Score**")
            fig_att, ax_att = plt.subplots(figsize=(6.5, 4.5))
            sns.regplot(
                data=clean_df,
                x="attendance_pct",
                y=TARGET_COLUMN,
                scatter_kws={"alpha": 0.5, "color": "#2ca02c"},
                line_kws={"color": "#d62728"},
                ax=ax_att,
            )
            ax_att.set_xlabel("Attendance (%)")
            ax_att.set_ylabel("Final Exam Score")
            plt.tight_layout()
            st.pyplot(fig_att)
            plt.close(fig_att)
            st.caption("Students with higher attendance consistently avoid the lowest exam scores.")

    # --- TAB 3: MODEL COMPARISON & PROOF ---
    with tab_models:
        st.subheader("Step 3: How Accurate Is the AI?")
        st.write(
            f"We trained both AI models on **{metrics['train_samples']:,} students** and tested them on "
            f"**{metrics['test_samples']:,} unseen students** to compare their accuracy."
        )

        rows = []
        for model_name in ["Random Forest", "Decision Tree"]:
            reg_m = metrics["regression"][model_name]
            clf_m = metrics["classification"][model_name]
            rows.append(
                {
                    "AI Model": model_name,
                    "Score Pattern Match (R²)": f"{reg_m['r2'] * 100:.1f}%",
                    "Typical Error (± Marks)": f"±{reg_m['mae']} marks",
                    "Grade Category Accuracy": f"{clf_m['accuracy'] * 100:.0f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**What Matters Most? (Feature Importance)**")
            imp_df = pd.DataFrame(
                {
                    "Factor": [COLUMN_LABELS[k] for k in metrics["feature_importance"].keys()],
                    "Importance (%)": [v * 100 for v in metrics["feature_importance"].values()],
                }
            )
            fig_imp, ax_imp = plt.subplots(figsize=(6.5, 4.5))
            sns.barplot(data=imp_df, x="Importance (%)", y="Factor", hue="Factor", legend=False, ax=ax_imp)
            ax_imp.set_title("How Much Each Factor Influences the Prediction")
            plt.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

        with col_m2:
            st.markdown("**Prediction Error Comparison (Lower Bar = Better)**")
            err_df = pd.DataFrame(
                [
                    {"Model": m, "Metric": "Avg. Error (MAE)", "Marks": metrics["regression"][m]["mae"]}
                    for m in ["Decision Tree", "Random Forest"]
                ]
                + [
                    {"Model": m, "Metric": "Root Error (RMSE)", "Marks": metrics["regression"][m]["rmse"]}
                    for m in ["Decision Tree", "Random Forest"]
                ]
            )
            fig_err, ax_err = plt.subplots(figsize=(6.5, 4.5))
            sns.barplot(data=err_df, x="Metric", y="Marks", hue="Model", ax=ax_err)
            ax_err.set_ylabel("Error (Exam Marks)")
            ax_err.set_title("Random Forest Makes Smaller Errors Than Decision Tree")
            plt.tight_layout()
            st.pyplot(fig_err)
            plt.close(fig_err)

        st.divider()
        st.subheader("Real Proof: Actual Score vs. Both AI Models")
        sample_df = clean_df.sample(n=15, random_state=42).copy()
        rf_preds = models["Random Forest"]["reg"].predict(sample_df[FEATURE_COLUMNS]).clip(0.0, 100.0)
        dt_preds = models["Decision Tree"]["reg"].predict(sample_df[FEATURE_COLUMNS]).clip(0.0, 100.0)
        proof_df = pd.DataFrame(
            {
                "Student ID": sample_df["student_id"],
                "Attendance (%)": sample_df["attendance_pct"],
                "Internal Marks": sample_df["internal_assessment"],
                "Study Hours": sample_df["study_hours"],
                "Actual Final Score": sample_df[TARGET_COLUMN],
                "Random Forest Pred": rf_preds.round(1),
                "RF Diff": (rf_preds - sample_df[TARGET_COLUMN]).round(1),
                "Decision Tree Pred": dt_preds.round(1),
                "DT Diff": (dt_preds - sample_df[TARGET_COLUMN]).round(1),
            }
        )
        st.dataframe(proof_df, width="stretch", hide_index=True)

    # --- TAB 4: LIVE PREDICTION ---
    with tab_predict:
        st.subheader("Step 4: Predict a Student's Score")
        pred_header_l, pred_header_r = st.columns([1.5, 1])
        with pred_header_l:
            st.write("Move the sliders below to test any student profile and see the AI's prediction live.")
        with pred_header_r:
            selected_model = st.selectbox(
                "Choose AI Model for Prediction",
                options=["Random Forest", "Decision Tree"],
                index=0,
                help="Random Forest (200 trees) is more accurate than a single Decision Tree.",
            )

        p_col1, p_col2 = st.columns([1.2, 1])
        with p_col1:
            attendance = st.slider("Attendance (%)", 0.0, 100.0, 82.0, 0.5)
            previous_marks = st.slider("Previous Exam Marks", 0.0, 100.0, 74.0, 0.5)
            internal_marks = st.slider("Internal Assessment Marks", 0.0, 100.0, 76.0, 0.5)
            assignment_marks = st.slider("Assignment Marks", 0.0, 100.0, 80.0, 0.5)
            study_hours = st.slider("Study Hours / Day", 0.0, 12.0, 4.5, 0.5)

        input_df = pd.DataFrame(
            [
                {
                    "attendance_pct": attendance,
                    "previous_exam_marks": previous_marks,
                    "internal_assessment": internal_marks,
                    "assignment_marks": assignment_marks,
                    "study_hours": study_hours,
                }
            ]
        )

        reg_model = models[selected_model]["reg"]
        predicted_score = float(reg_model.predict(input_df)[0])
        predicted_score = max(0.0, min(100.0, predicted_score))
        predicted_level = assign_performance_level(predicted_score)
        diff_from_avg = predicted_score - avg_score

        with p_col2:
            with st.container(border=True):
                st.caption(f"Predicted by {selected_model}")
                st.metric(
                    "Estimated Final Exam Score",
                    f"{predicted_score:.1f} / 100",
                    delta=f"{diff_from_avg:+.1f} vs class avg ({avg_score:.1f})",
                )
                st.info(f"**Performance Level:** {predicted_level}")

                st.markdown("**Actionable Insights:**")
                for tip in get_recommendations(
                    attendance, previous_marks, internal_marks, assignment_marks, study_hours
                ):
                    st.write(f"- {tip}")

        st.divider()
        st.subheader("Batch Prediction (Multiple Students)")
        with st.container(border=True):
            b_col1, b_col2 = st.columns([1.4, 1])
            with b_col1:
                st.markdown("**Upload Student CSV (Drag & Drop Supported)**")
                st.caption(
                    "Required columns: " + ", ".join(f"`{col}`" for col in FEATURE_COLUMNS)
                )
            with b_col2:
                sample_batch_path = DATA_DIR / "sample_batch_students.csv"
                if sample_batch_path.exists():
                    st.download_button(
                        "Download Sample CSV (50 Students)",
                        data=sample_batch_path.read_bytes(),
                        file_name="sample_batch_students.csv",
                        mime="text/csv",
                        width="stretch",
                    )

            uploaded_file = st.file_uploader(
                "Drag and drop your CSV file here, or click Browse files",
                type=["csv"],
            )
            use_sample_demo = st.checkbox(
                "Or test immediately with the 50 sample demo students (no upload needed)"
            )

            batch_df = None
            if uploaded_file is not None:
                batch_df = pd.read_csv(uploaded_file)
            elif use_sample_demo and sample_batch_path.exists():
                batch_df = pd.read_csv(sample_batch_path)

            if batch_df is not None:
                missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required columns: {', '.join(missing_cols)}")
                else:
                    batch_preds = reg_model.predict(batch_df[FEATURE_COLUMNS]).clip(0.0, 100.0)
                    result_df = batch_df.copy()
                    result_df["predicted_final_score"] = batch_preds.round(1)
                    result_df["predicted_performance_level"] = [
                        assign_performance_level(s) for s in batch_preds
                    ]
                    st.dataframe(result_df, width="stretch", hide_index=True)
                    st.download_button(
                        "Download Predictions CSV",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="student_predictions.csv",
                        mime="text/csv",
                    )


if __name__ == "__main__":
    main()
