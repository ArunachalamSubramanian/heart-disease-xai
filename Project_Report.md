# Explainable AI-Based Heart Disease Prediction Using XGBoost and SHAP

## Chapter 1 — Introduction
**Background:** Cardiovascular diseases remain a leading cause of mortality worldwide. Early risk identification supports timely preventive intervention. Machine learning models can learn patterns from routine clinical measurements to estimate heart disease risk.

**Motivation:** High-performing ensemble models such as XGBoost often operate as black boxes. In healthcare applications, predictive accuracy alone is insufficient; transparency and feature-level interpretability are essential for building trust and understanding model behavior.

**Problem Statement:** How can an XGBoost-based heart disease prediction model provide competitive predictive performance while offering clear, patient-specific explanations of the factors influencing each prediction?

**Objectives:**
1. Inspect, clean, and preprocess the UCI Cleveland Heart Disease dataset without data leakage.
2. Compare XGBoost against Logistic Regression, Decision Tree, and Random Forest models.
3. Evaluate all models using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrices.
4. Apply SHAP (SHapley Additive exPlanations) for both global and local interpretability.
5. Identify the most influential clinical features affecting XGBoost predictions.
6. Deliver an interactive Streamlit web application for educational and research demonstration.

**Scope & Domain:** Artificial Intelligence and Machine Learning — Explainable Artificial Intelligence (XAI) for Healthcare. This system is designed strictly for educational and research purposes and is not a medical diagnostic tool.

---

## Chapter 2 — Literature Survey

### 2.1 Traditional Heart Disease Prediction & Model Comparisons
Clinical risk prediction on tabular datasets like the UCI Heart Disease repository dates back to Detrano et al. (1989) using logistic-regression-derived discriminant functions (~77% accuracy). Modern studies compare linear baselines (Logistic Regression), single Decision Trees, Random Forests, Support Vector Machines, and gradient-boosted ensembles such as XGBoost (Chen & Guestrin, 2016; Mohan et al., 2019; Doki et al., 2022).

### 2.2 Explainable AI in Healthcare, SHAP, and LIME
Amann et al. (2020) emphasized that explainability in clinical decision support spans technological, medical, legal, and patient-autonomy dimensions. Two foundational post-hoc XAI methods address this need:
- **LIME** (Ribeiro, Singh & Guestrin, 2016) approximates any classifier locally around a prediction using perturbed samples and a sparse interpretable surrogate model.
- **SHAP** (Lundberg & Lee, 2017; Lundberg et al., 2020) assigns additive feature attributions grounded in cooperative game theory (Shapley values), providing theoretical guarantees of local accuracy, missingness, and consistency, along with fast exact computation for tree ensembles (`TreeExplainer`). SHAP was selected over LIME for this project because it unifies global and local explanations with consistent Shapley attributions.

### 2.3 Verified Research Survey Table

| Paper Title | Authors | Year | Venue | DOI | Dataset / Scope | Algorithms / XAI | Key Findings & Gap |
|---|---|---|---|---|---|---|---|
| International application of a new probability algorithm for the diagnosis of coronary artery disease | Detrano et al. | 1989 | *American Journal of Cardiology* | — | UCI Cleveland & multi-center cohorts | Logistic discriminant function (No XAI) | Foundational ~77% accuracy on Cleveland data; no modern ML comparison or XAI. |
| "Why Should I Trust You?": Explaining the Predictions of Any Classifier | Ribeiro, Singh & Guestrin | 2016 | *ACM SIGKDD* | `10.1145/2939672.2939778` | Text, image, tabular benchmarks | LIME (Local surrogate XAI) | Introduced local model-agnostic explanations; perturbations can be unstable compared to Shapley values. |
| XGBoost: A Scalable Tree Boosting System | Chen & Guestrin | 2016 | *ACM SIGKDD* | `10.1145/2939672.2939785` | Tabular benchmarks | XGBoost | Regularized gradient-boosted trees with strong tabular performance; inherently black-box without XAI. |
| A Unified Approach to Interpreting Model Predictions | Lundberg & Lee | 2017 | *NeurIPS* | `10.48550/arXiv.1705.07874` | Various | SHAP | Unified additive feature attribution grounded in Shapley values; needs domain-specific clinical apps. |
| Effective Heart Disease Prediction Using Hybrid Machine Learning Techniques | Mohan, Thirumalai & Srivastava | 2019 | *IEEE Access* | `10.1109/ACCESS.2019.2923707` | UCI Cleveland | Hybrid HRFLM (RF + Linear Model), no XAI | Improved predictive performance via hybrid modeling, but lacks patient-level explainability. |
| From local explanations to global understanding with explainable AI for trees | Lundberg et al. | 2020 | *Nature Machine Intelligence* | `10.1038/s42256-019-0138-9` | Medical & tabular datasets | TreeExplainer SHAP | Enabled exact polynomial-time local and global explanations for tree ensembles like XGBoost. |
| Explainability for artificial intelligence in healthcare: a multidisciplinary perspective | Amann et al. | 2020 | *BMC Medical Informatics and Decision Making* | `10.1186/s12911-020-01332-6` | Healthcare CDSS review | Multidisciplinary XAI analysis | Established ethical, clinical, and legal need for explainability; conceptual rather than an implementation. |
| Heart Disease Prediction Using XGBoost | Doki et al. | 2022 | *IEEE ICICICT* | `10.1109/ICICICT54557.2022.9917678` | Heart disease tabular data | XGBoost (No XAI) | Demonstrated XGBoost effectiveness for heart disease prediction, but omitted explainability. |
| XGBoost-Enhanced Prediction and Interpretation of Heart Disease Using SHAP Values | Mao, Jiang, Sun & Zeng | 2023 | *IEEE ICCBD+AI* | `10.1109/iccbd-ai62252.2023.00134` | Clinical heart disease data | XGBoost + SHAP | Combined XGBoost with SHAP feature interpretation; motivates interactive, reproducible student/research tools. |

**Research Gap:** Many heart disease prediction systems optimize classification metrics while providing limited transparency for individual predictions. Integrating XGBoost with SHAP bridges predictive modeling and patient-level interpretability in a practical interactive system.

---

## Chapter 3 — Dataset Understanding & Preprocessing

### 3.1 Dataset Profile
- **Source:** UCI Machine Learning Repository — Cleveland Heart Disease (`processed.cleveland.data`, copied to `dataset/heart_disease.csv`)
- **Dimensions:** 303 records, 14 columns (13 clinical features + 1 target)
- **Duplicate Records:** 0
- **Missing Values:** 6 entries marked `?` (`ca`: 4 missing, `thal`: 2 missing)
- **Target Transformation:** Original `num` (`0`: 164, `1`: 55, `2`: 36, `3`: 35, `4`: 13) converted to binary:
  - `0` = No Heart Disease: **164 records (54.13%)**
  - `1` = Heart Disease (`1–4`): **139 records (45.87%)**

### 3.2 Data Dictionary

| Feature | Type | Values / Range | Description |
|---|---|---|---|
| `age` | Numerical | 29 – 77 | Patient age in years |
| `sex` | Categorical (Binary) | `0` = Female, `1` = Male | Biological sex |
| `cp` | Categorical (Nominal) | `1`–`4` | Chest pain type (`1`: typical angina, `2`: atypical angina, `3`: non-anginal pain, `4`: asymptomatic) |
| `trestbps` | Numerical | 94 – 200 | Resting blood pressure on admission (mm Hg) |
| `chol` | Numerical | 126 – 564 | Serum cholesterol (mg/dl) |
| `fbs` | Categorical (Binary) | `0` = False, `1` = True | Fasting blood sugar > 120 mg/dl |
| `restecg` | Categorical (Nominal) | `0`, `1`, `2` | Resting ECG (`0`: normal, `1`: ST-T abnormality, `2`: LV hypertrophy) |
| `thalach` | Numerical | 71 – 202 | Maximum heart rate achieved (bpm) |
| `exang` | Categorical (Binary) | `0` = No, `1` = Yes | Exercise-induced angina |
| `oldpeak` | Numerical | 0.0 – 6.2 | ST depression induced by exercise relative to rest |
| `slope` | Categorical (Ordinal) | `1`, `2`, `3` | Slope of peak exercise ST segment (`1`: upsloping, `2`: flat, `3`: downsloping) |
| `ca` | Numerical / Count | `0` – `3` (4 missing) | Number of major vessels colored by fluoroscopy |
| `thal` | Categorical (Nominal) | `3`, `6`, `7` (2 missing) | Thalassemia (`3`: normal, `6`: fixed defect, `7`: reversible defect) |
| `target` | Binary Target | `0`, `1` | Heart disease status (`0`: <50% narrowing, `1`: >50% narrowing) |

### 3.3 Leak-Free Preprocessing Pipeline
1. Stratified 80/20 train-test split (`242` training rows: 131 negative / 111 positive; `61` test rows: 33 negative / 28 positive; `random_state=42`).
2. Imputation fitted **only on training data**: median for `ca`, mode for `thal`.
3. `StandardScaler` fitted **only on training numerical columns** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) and applied to test data.

---

## Chapter 4 — Implementation & XGBoost Overview
- **Comparison Models:** Logistic Regression (`max_iter=1000`), Decision Tree, Random Forest (`n_estimators=100`), and XGBoost (`eval_metric="logloss"`).
- **XGBoost Principles:** Gradient-boosted decision trees trained sequentially where each tree fits residual gradients to correct prior errors, controlled via learning rate, tree depth, number of estimators, and L1/L2 regularization to limit overfitting.
- **SHAP Integration:** `shap.Explainer(model, X_train_scaled)` computes global importance (`shap_summary.png`, `shap_bar.png`) and local waterfall attributions (`shap_waterfall.png` and live Streamlit predictions).

---

## Chapter 5 — Experimental Results and Discussion

### 5.1 Actual Model Evaluation Metrics (61 Held-Out Test Samples)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9513 |
| Decision Tree | 0.7213 | 0.6571 | 0.8214 | 0.7302 | 0.7289 |
| Random Forest | 0.9016 | 0.8438 | 0.9643 | 0.9000 | 0.9513 |
| XGBoost | 0.8525 | 0.7879 | 0.9286 | 0.8525 | 0.9188 |

### 5.2 Honest Model Selection & Discussion
- **Best Empirical Performer:** **Random Forest** achieved the highest Accuracy (`0.9016`), Precision (`0.8438`), Recall (`0.9643`), and F1-score (`0.9000`), tying with Logistic Regression on ROC-AUC (`0.9513`).
- **Role of XGBoost:** XGBoost achieved strong Recall (`0.9286`, matching Logistic Regression) and `0.9188` ROC-AUC on this small 303-row dataset, where single-split variance is sensitive to a handful of test patients. In accordance with the research design, Random Forest is reported honestly as the top test-set performer, while XGBoost is paired with SHAP to demonstrate gradient-boosted tree explainability.

### 5.3 Actual Global SHAP Feature Importances (Mean |SHAP Value|)
1. `ca` (`1.4102`)
2. `thal` (`1.0947`)
3. `cp` (`0.9042`)
4. `sex` (`0.8766`)
5. `age` (`0.7770`)
6. `slope` (`0.7074`)
7. `oldpeak` (`0.5217`)
8. `chol` (`0.5201`)
9. `thalach` (`0.5192`)

---

## Chapter 6 — Conclusion, Limitations, and Future Work
**Conclusion:** The project delivers a leak-free ML evaluation pipeline, honest multi-model benchmarking, global and local SHAP explanations for XGBoost, and an interactive Streamlit web application.

**Limitations:**
- Small sample size (303 records; 61 test instances) from a single historical clinical cohort.
- SHAP values explain model behavior rather than proving physiological causation.
- Not clinically validated and not a substitute for professional medical diagnosis.

**Future Enhancements:**
1. Validate on larger, multi-center clinical cohorts and perform k-fold cross-validation.
2. Compare SHAP with LIME and counterfactual explanations.
3. Evaluate model calibration, fairness across demographics, and uncertainty estimates.

---

## References
1. Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.
2. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *ACM SIGKDD*. DOI: `10.1145/2939672.2939778`.
3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *ACM SIGKDD*. DOI: `10.1145/2939672.2939785`.
4. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS 30)*. DOI: `10.48550/arXiv.1705.07874`.
5. Mohan, S., Thirumalai, C., & Srivastava, G. (2019). Effective Heart Disease Prediction Using Hybrid Machine Learning Techniques. *IEEE Access*, 7, 81542–81554. DOI: `10.1109/ACCESS.2019.2923707`.
6. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67. DOI: `10.1038/s42256-019-0138-9`.
7. Amann, J., Blasimme, A., Vayena, E., Frey, D., & Madai, V. I. (2020). Explainability for artificial intelligence in healthcare: a multidisciplinary perspective. *BMC Medical Informatics and Decision Making*, 20, 310. DOI: `10.1186/s12911-020-01332-6`.
8. Doki, S., et al. (2022). Heart Disease Prediction Using XGBoost. *IEEE ICICICT*. DOI: `10.1109/ICICICT54557.2022.9917678`.
9. Mao, Q., Jiang, W., Sun, G., & Zeng, D. (2023). XGBoost-Enhanced Prediction and Interpretation of Heart Disease Using SHAP Values. *IEEE ICCBD+AI*. DOI: `10.1109/iccbd-ai62252.2023.00134`.
