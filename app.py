from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"

NUMERICAL_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]

FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar > 120 mg/dl",
    "restecg": "Resting ECG",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "ST Slope",
    "ca": "Major Vessels (Fluoroscopy)",
    "thal": "Thalassemia",
}

st.set_page_config(
    page_title="Heart Disease Prediction with XAI",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    background = pd.read_pickle(MODELS_DIR / "X_train_background.pkl")
    explainer = shap.Explainer(model, background)
    return model, scaler, explainer


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Heart Disease Prediction", "Explainability", "Model Performance"],
)

st.sidebar.markdown("---")
st.sidebar.warning(
    "Educational & research tool only. Not a substitute for professional medical diagnosis."
)

if page == "Home":
    st.title("Explainable AI-Based Heart Disease Prediction")
    st.markdown(
        """
        ### Project Overview
        This educational and research application predicts the likelihood of heart disease
        from clinical patient attributes using **XGBoost** and explains each prediction
        using **SHAP (SHapley Additive exPlanations)**.

        ### Objectives
        - Preprocess the **UCI Cleveland Heart Disease** dataset without data leakage.
        - Compare **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost**.
        - Provide both **global** (population-level) and **local** (patient-level) SHAP explanations.
        - Deliver an interactive risk-assessment demonstration interface.

        ### Technology Stack
        - **Data & ML:** Python, Pandas, NumPy, Scikit-learn, XGBoost
        - **Explainability (XAI):** SHAP
        - **Visualization & UI:** Matplotlib, Seaborn, Streamlit

        ### Disclaimer
        > **This system is developed for educational and research purposes and should not be used as a substitute for professional medical diagnosis.**
        """
    )

elif page == "Heart Disease Prediction":
    st.title("Heart Disease Risk Prediction & Explanation")
    st.write(
        "Enter clinical parameters matching the **UCI Cleveland Heart Disease** schema to obtain a risk estimate and SHAP feature explanation."
    )

    try:
        model, scaler, explainer = load_artifacts()
    except FileNotFoundError as exc:
        st.error(
            f"Required model artifact missing: {exc}. Please run `src/train.py` first."
        )
        st.stop()

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=54)
            sex = st.selectbox(
                "Sex",
                options=[1, 0],
                format_func=lambda x: "Male (1)" if x == 1 else "Female (0)",
            )
            cp = st.selectbox(
                "Chest Pain Type (cp)",
                options=[1, 2, 3, 4],
                index=3,
                format_func=lambda x: {
                    1: "1 - Typical Angina",
                    2: "2 - Atypical Angina",
                    3: "3 - Non-anginal Pain",
                    4: "4 - Asymptomatic",
                }[x],
            )
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=130
            )
            chol = st.number_input(
                "Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=246
            )

        with col2:
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                options=[0, 1],
                format_func=lambda x: "True (1)" if x == 1 else "False (0)",
            )
            restecg = st.selectbox(
                "Resting ECG Results",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "0 - Normal",
                    1: "1 - ST-T Wave Abnormality",
                    2: "2 - Left Ventricular Hypertrophy",
                }[x],
            )
            thalach = st.number_input(
                "Maximum Heart Rate Achieved (bpm)", min_value=60, max_value=220, value=150
            )
            exang = st.selectbox(
                "Exercise-Induced Angina",
                options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            )

        with col3:
            oldpeak = st.number_input(
                "ST Depression (Oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1
            )
            slope = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                options=[1, 2, 3],
                index=1,
                format_func=lambda x: {
                    1: "1 - Upsloping",
                    2: "2 - Flat",
                    3: "3 - Downsloping",
                }[x],
            )
            ca = st.selectbox(
                "Number of Major Vessels Colored by Fluoroscopy (ca)",
                options=[0, 1, 2, 3],
            )
            thal = st.selectbox(
                "Thalassemia (thal)",
                options=[3, 6, 7],
                format_func=lambda x: {
                    3: "3 - Normal",
                    6: "6 - Fixed Defect",
                    7: "7 - Reversible Defect",
                }[x],
            )

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_data = pd.DataFrame(
            {
                "age": [float(age)],
                "sex": [float(sex)],
                "cp": [float(cp)],
                "trestbps": [float(trestbps)],
                "chol": [float(chol)],
                "fbs": [float(fbs)],
                "restecg": [float(restecg)],
                "thalach": [float(thalach)],
                "exang": [float(exang)],
                "oldpeak": [float(oldpeak)],
                "slope": [float(slope)],
                "ca": [float(ca)],
                "thal": [float(thal)],
            }
        )

        input_scaled = input_data.copy()
        input_scaled[NUMERICAL_COLS] = scaler.transform(input_data[NUMERICAL_COLS])

        prediction = int(model.predict(input_scaled)[0])
        probability = float(model.predict_proba(input_scaled)[0][1] * 100.0)

        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(
                f"**Heart Disease Risk Detected** — Predicted Probability: **{probability:.1f}%**"
            )
        else:
            st.success(
                f"**Low Heart Disease Risk** — Predicted Probability: **{probability:.1f}%**"
            )

        st.caption(
            "Disclaimer: This output is generated by a machine learning model for educational/research demonstration and is not a medical diagnosis."
        )

        # Compute real SHAP explanation relative to training background
        shap_exp = explainer(input_scaled)
        shap_vals = shap_exp.values[0]
        raw_vals = input_data.iloc[0]

        contrib_df = pd.DataFrame(
            {
                "Feature": [FEATURE_LABELS[col] for col in input_data.columns],
                "Patient Value": [raw_vals[col] for col in input_data.columns],
                "SHAP Contribution": shap_vals,
                "Direction": [
                    "Increased Risk" if v > 0 else "Reduced Risk" if v < 0 else "Neutral"
                    for v in shap_vals
                ],
                "Abs_SHAP": np.abs(shap_vals),
            }
        ).sort_values("Abs_SHAP", ascending=False)

        left_col, right_col = st.columns([1, 1.3])
        with left_col:
            st.subheader("Major Contributing Features")
            top_df = contrib_df.head(6)[
                ["Feature", "Patient Value", "Direction", "SHAP Contribution"]
            ].copy()
            top_df["SHAP Contribution"] = top_df["SHAP Contribution"].map(
                lambda v: f"{v:+.3f}"
            )
            st.dataframe(top_df, width="stretch", hide_index=True)

        with right_col:
            st.subheader("SHAP Waterfall Plot")
            # Display unscaled patient values on waterfall for readability
            display_exp = shap.Explanation(
                values=shap_exp.values[0],
                base_values=shap_exp.base_values[0],
                data=raw_vals.values,
                feature_names=list(input_data.columns),
            )
            fig, _ = plt.subplots(figsize=(8, 5))
            shap.plots.waterfall(display_exp, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)

elif page == "Explainability":
    st.title("Global & Local SHAP Explainability")
    st.write(
        "Global SHAP plots summarize which clinical features drive XGBoost predictions across the test set, while the waterfall plot shows a patient-level breakdown."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("SHAP Summary (Beeswarm) Plot")
        summary_path = PLOTS_DIR / "shap" / "shap_summary.png"
        if summary_path.exists():
            st.image(str(summary_path), width="stretch")

    with col2:
        st.subheader("Global Feature Importance (SHAP Bar Plot)")
        bar_path = PLOTS_DIR / "shap" / "shap_bar.png"
        if bar_path.exists():
            st.image(str(bar_path), width="stretch")

    st.subheader("Sample Test Patient Waterfall Explanation")
    waterfall_path = PLOTS_DIR / "shap" / "shap_waterfall.png"
    if waterfall_path.exists():
        st.image(str(waterfall_path), width="stretch")

    imp_csv = MODELS_DIR / "shap_feature_importance.csv"
    if imp_csv.exists():
        st.subheader("Mean |SHAP| Feature Importance Table")
        st.dataframe(pd.read_csv(imp_csv), width="stretch", hide_index=True)

elif page == "Model Performance":
    st.title("Model Performance & Comparison")

    comp_csv = MODELS_DIR / "model_comparison.csv"
    if comp_csv.exists():
        results_df = pd.read_csv(comp_csv, index_col=0)
        st.subheader("Evaluation Metrics on Held-Out Test Set (20%)")
        st.dataframe(results_df.style.format("{:.4f}"), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Metric Comparison Chart")
        comp_img = PLOTS_DIR / "model_comparison.png"
        if comp_img.exists():
            st.image(str(comp_img), width="stretch")

    with col2:
        st.subheader("ROC Curve Comparison")
        roc_img = PLOTS_DIR / "roc_curve_comparison.png"
        if roc_img.exists():
            st.image(str(roc_img), width="stretch")

    st.subheader("Confusion Matrices")
    cm_cols = st.columns(4)
    cm_files = [
        ("Logistic Regression", "logistic_regression_cm.png"),
        ("Decision Tree", "decision_tree_cm.png"),
        ("Random Forest", "random_forest_cm.png"),
        ("XGBoost", "xgboost_cm.png"),
    ]
    for col, (title, fname) in zip(cm_cols, cm_files):
        fpath = PLOTS_DIR / fname
        if fpath.exists():
            with col:
                st.caption(title)
                st.image(str(fpath), width="stretch")
