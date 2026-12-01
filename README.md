# Explainable AI-Based Heart Disease Prediction Using XGBoost and SHAP

An educational and research machine learning system that predicts heart disease risk from clinical attributes using **XGBoost** (benchmarked against Logistic Regression, Decision Tree, and Random Forest) and explains predictions globally and locally using **SHAP (SHapley Additive exPlanations)** in an interactive **Streamlit** application.

---

## 1. Problem Statement
While machine learning models can achieve strong predictive performance on clinical tabular data, complex ensemble models often behave as black boxes. In healthcare applications, predictive accuracy alone is not enough—stakeholders need transparent explanations of how individual clinical features contribute to a risk prediction.

## 2. Objectives
- Clean and preprocess the UCI Cleveland Heart Disease dataset with a leak-free train/test pipeline.
- Train and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost.
- Evaluate models using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrices.
- Apply SHAP to obtain global feature importance and patient-level local explanations.
- Build an interactive multi-page Streamlit demonstration app.

## 3. Dataset
- **Source:** UCI Machine Learning Repository — Cleveland Heart Disease (`processed.cleveland.data`)
- **Records & Features:** 303 records, 13 clinical features, 0 duplicates, 6 missing entries (`ca`: 4, `thal`: 2)
- **Target Transformation:** Multi-class `num` (`0`–`4`) converted to binary (`0` = No Heart Disease [164], `1` = Heart Disease [139])

## 4. Methodology
1. **Leak-Free Preprocessing (`src/preprocessing.py`):** Stratified 80/20 split (242 train / 61 test) followed by training-only imputation (median for `ca`, mode for `thal`) and `StandardScaler` on numerical columns.
2. **Exploratory Data Analysis (`src/eda.py`):** Class balance, age, sex, chest pain, cholesterol, resting BP, max heart rate, and correlation heatmap plots saved to `plots/eda/`.
3. **Model Training & Evaluation (`src/train.py`):** Evaluates Logistic Regression, Decision Tree, Random Forest, and XGBoost; saves models, metrics (`models/model_comparison.csv`), confusion matrices, ROC curve comparison, and metric bar chart to `plots/`.
4. **SHAP Explainability (`src/explain.py`):** Computes global beeswarm/bar plots and local waterfall plots using training background data (`models/X_train_background.pkl`).
5. **Interactive App (`app.py`):** Four-page Streamlit UI (*Home*, *Heart Disease Prediction*, *Explainability*, *Model Performance*).

## 5. Experimental Results (61 Test Samples)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9513 |
| Decision Tree | 0.7213 | 0.6571 | 0.8214 | 0.7302 | 0.7289 |
| Random Forest | 0.9016 | 0.8438 | 0.9643 | 0.9000 | 0.9513 |
| XGBoost | 0.8525 | 0.7879 | 0.9286 | 0.8525 | 0.9188 |

- **Model Selection Note:** Random Forest achieved the highest test Accuracy (`90.16%`), Recall (`96.43%`), and F1-score (`90.00%`), tying Logistic Regression on ROC-AUC (`0.9513`). XGBoost achieved `85.25%` Accuracy and `92.86%` Recall and is paired with SHAP as the project's explainable gradient-boosting framework.

## 6. SHAP Findings
- **Global Top Features (Mean |SHAP|):** `ca` (`1.410`), `thal` (`1.095`), `cp` (`0.904`), `sex` (`0.877`), `age` (`0.777`), `slope` (`0.707`).
- **Local Explanations:** Live predictions render both a feature-direction table (`Increased Risk` / `Reduced Risk`) and a SHAP waterfall plot relative to the training baseline.

## 7. Installation & How to Run

```bash
git clone <your-repo-url>
cd heart-disease-xai
pip install -r requirements.txt
```

Run the pipeline and launch the app from the project root:

```bash
python src/preprocessing.py
python src/eda.py
python src/train.py
python src/explain.py
streamlit run app.py
```

## 8. Limitations
- Small dataset size (303 records) from a single clinical center.
- SHAP values explain how the trained model arrives at predictions, not clinical causation.
- External validation is required before any clinical consideration.

## 9. Disclaimer
**This system is developed for educational and research purposes and should not be used as a substitute for professional medical diagnosis.**
