# Presentation: Explainable AI-Based Heart Disease Prediction

## Slide 1: Title Slide
- **Title:** Explainable AI-Based Heart Disease Prediction Using XGBoost and SHAP
- **Domain:** Artificial Intelligence and Machine Learning (Explainable AI for Healthcare)
- **Purpose:** Educational & Research Risk-Assessment System

## Slide 2: Introduction
- Cardiovascular disease is a leading global health concern.
- Machine learning predicts risk from clinical measurements, but complex models act as black boxes.
- Healthcare applications require both accuracy and transparent explanations.

## Slide 3: Problem Statement & Research Question
- **Problem:** Complex ML models lack transparency at the individual patient level.
- **Research Question:** How can an XGBoost-based heart disease prediction model provide accurate predictions while explaining the factors influencing each prediction?

## Slide 4: Objectives
- Preprocess the UCI Cleveland dataset without data leakage.
- Compare Logistic Regression, Decision Tree, Random Forest, and XGBoost.
- Apply SHAP for global and patient-specific local explanations.
- Build an interactive Streamlit web application.

## Slide 5: Literature Survey
- **Ribeiro et al. (2016):** LIME for local surrogate explanations (`10.1145/2939672.2939778`).
- **Lundberg & Lee (2017) & Lundberg et al. (2020):** SHAP & TreeExplainer (`10.48550/arXiv.1705.07874`, `10.1038/s42256-019-0138-9`).
- **Mohan et al. (2019), Doki et al. (2022), Mao et al. (2023):** ML & XGBoost+SHAP for heart disease prediction.

## Slide 6: Research Gap
- Many prediction systems stop at binary outputs and aggregate metrics.
- Practical tools are needed that pair predictions with clear patient-level feature attributions.

## Slide 7: Proposed System
- **Prediction:** XGBoost compared against LR, DT, and RF.
- **Explainability:** SHAP (Global beeswarm/bar + Local waterfall explanations).
- **Interface:** Multi-page Streamlit application.

## Slide 8: System Architecture
`UCI Cleveland Data -> Train/Test Split (80/20) -> Train-Only Imputation & Scaling -> Model Training & Comparison -> XGBoost + SHAP -> Streamlit UI`

## Slide 9: Dataset & Preprocessing
- **Dataset:** UCI Cleveland Heart Disease (`303` records, `13` features, `0` duplicates, `6` missing values).
- **Target:** `0` = No Disease (`164`), `1` (`1–4`) = Heart Disease (`139`).
- **Leak-Free Pipeline:** Split first, then fit median/mode imputation and `StandardScaler` on training data only.

## Slide 10: Algorithms Evaluated
- Logistic Regression (Linear Baseline)
- Decision Tree
- Random Forest (Bagged Tree Ensemble)
- XGBoost (Regularized Gradient-Boosted Trees)

## Slide 11: Results & Model Comparison (Test Set, n = 61)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 86.9% | 81.3% | 92.9% | 86.7% | 0.951 |
| Decision Tree | 72.1% | 65.7% | 82.1% | 73.0% | 0.729 |
| Random Forest | 90.2% | 84.4% | 96.4% | 90.0% | 0.951 |
| XGBoost | 85.2% | 78.8% | 92.9% | 85.2% | 0.919 |
- Random Forest performed best overall on the test split; XGBoost achieved 92.9% recall and powers the SHAP XAI pipeline.

## Slide 12: SHAP Explainability
- **Top Global Drivers (Mean |SHAP|):** `ca` (1.410), `thal` (1.095), `cp` (0.904), `sex` (0.877), `age` (0.777), `slope` (0.707).
- **Local Explanation:** Waterfall plot and risk-direction table show how each clinical value pushes risk up or down.

## Slide 13: Interactive Streamlit Application
- **Pages:** Home, Heart Disease Prediction, Explainability, Model Performance.
- Live prediction probability + real-time SHAP waterfall plot + educational disclaimer.

## Slide 14: Conclusion, Limitations & Future Work
- **Conclusion:** Demonstrates transparent risk prediction combining XGBoost and SHAP.
- **Limitations:** Small dataset (303 rows), no clinical causation claims, educational use only.
- **Future Work:** Larger multi-center datasets, k-fold CV, LIME/counterfactual comparisons.

## Slide 15: References
- Detrano et al. (1989), *Am. J. Cardiol.* | Chen & Guestrin (2016), *KDD*
- Ribeiro et al. (2016), *KDD* | Lundberg & Lee (2017), *NeurIPS* | Lundberg et al. (2020), *Nat. Mach. Intell.*
- Mohan et al. (2019), *IEEE Access* | Amann et al. (2020), *BMC Med. Inform.* | Mao et al. (2023), *IEEE ICCBD+AI*
