# Viva Questions and Answers

### Basic Questions

**1. What is heart disease prediction?**
It is the use of machine learning models to estimate the likelihood of heart disease from patient clinical measurements for risk assessment and educational/research analysis.

**2. Why did you select this project?**
In healthcare, accuracy alone is not enough—users need to understand *why* a model outputs a risk score. Combining XGBoost with SHAP addresses this transparency gap.

**3. What is machine learning?**
Machine learning is a subfield of AI in which algorithms learn statistical patterns from historical data to make predictions on unseen cases.

**4. What is XAI?**
Explainable AI (XAI) refers to methods that make the predictions and feature dependencies of machine learning models understandable to humans.

**5. What is XGBoost?**
XGBoost (eXtreme Gradient Boosting) is a regularized gradient-boosted decision tree ensemble that builds trees sequentially, where each new tree corrects residual errors from previous trees.

**6. What is SHAP?**
SHAP (SHapley Additive exPlanations) is a game-theoretic explainability framework that assigns each feature an additive contribution (Shapley value) explaining how it shifted a prediction relative to a baseline.

---

### Technical Questions

**7. Why XGBoost?**
XGBoost captures non-linear interactions in tabular clinical data, includes L1/L2 regularization to reduce overfitting, and integrates natively with SHAP's fast tree explainers.

**8. Why compare Logistic Regression, Decision Tree, and Random Forest?**
Logistic Regression provides a linear baseline, Decision Tree provides a simple single-tree baseline, and Random Forest provides a bagging ensemble comparison to evaluate whether gradient boosting improves performance.

**9. Why use SHAP over LIME?**
SHAP satisfies theoretical properties of local accuracy, missingness, and consistency using cooperative game theory and supports both global and local explanations consistently, whereas LIME relies on local random perturbations.

**10. Is SHAP a machine learning algorithm?**
No. XGBoost makes the prediction, and SHAP is a post-hoc explainability method that explains the trained model's output.

**11. What are Shapley values?**
From cooperative game theory, Shapley values fairly distribute a coalition's total payout among players based on marginal contributions across feature subsets. Here, features are players and the prediction difference from the baseline is the payout.

**12. What is the difference between global and local explanation?**
- **Global explanation** summarizes which features matter most across the entire dataset (beeswarm/bar plots).
- **Local explanation** explains one specific patient's prediction (waterfall plot).

**13. What is overfitting?**
Overfitting occurs when a model memorizes noise in the training set and fails to generalize to unseen test data (visible in our Decision Tree's lower test accuracy of 72.1%).

**14. What is regularization?**
Regularization penalizes excessive model complexity (such as leaf weights and tree count in XGBoost) to control overfitting.

**15. What is train-test split?**
Splitting the dataset into separate training (80%, 242 rows) and testing (20%, 61 rows) sets using stratification (`stratify=y`) so performance is evaluated on unseen patients.

**16. Why use ROC-AUC?**
ROC-AUC measures a classifier's ability to rank positive cases above negative cases across all classification thresholds.

**17. Why is Recall important in healthcare?**
Recall measures the proportion of true heart disease cases correctly detected. Missing a true positive (false negative) carries high risk, so high recall is especially important.

**18. What is data leakage, and how did you prevent it?**
Data leakage happens when test-set statistics influence training transformations. We prevented it by splitting train/test *first*, then fitting missing-value imputation (`ca`, `thal`) and `StandardScaler` exclusively on `X_train`.

---

### Project Questions

**19. What dataset did you use?**
The UCI Heart Disease — Cleveland Dataset (`processed.cleveland.data`).

**20. How many records are present?**
303 patient records with 0 duplicates and 6 missing values (`ca`: 4, `thal`: 2).

**21. What features are used?**
13 clinical features: `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, and `thal`.

**22. What is the target variable?**
Original `num` (0–4) binarized to `0` (No Heart Disease, 164 records) and `1` (Heart Disease, 139 records).

**23. Which model performed best?**
On the 61-patient test split, **Random Forest** performed best overall (Accuracy: 90.2%, Precision: 84.4%, Recall: 96.4%, F1: 90.0%, ROC-AUC: 0.951), while **XGBoost** achieved 85.2% Accuracy, 92.9% Recall, and 0.919 ROC-AUC and serves as our SHAP-explained model.

**24. Which features were most important in SHAP?**
Based on actual test-set Mean |SHAP| values for XGBoost, the top features were `ca` (1.410), `thal` (1.095), `cp` (0.904), `sex` (0.877), `age` (0.777), and `slope` (0.707).

**25. What does your SHAP waterfall plot show?**
It shows the expected baseline value $E[f(X)]$, the patient's final model output $f(x)$, and each feature's positive (red, increased risk) or negative (blue, reduced risk) contribution relative to the training baseline.

**26. What are the limitations?**
Small single-center dataset (303 rows), sensitivity of a single 61-row test split, and the fact that SHAP reflects model associations rather than clinical causation.

**27. Is this system a medical diagnostic tool?**
No. It is strictly an educational and research risk-assessment prototype.

**28. What can be done in the future?**
Cross-validation across larger multi-center datasets, comparing SHAP with LIME and counterfactual explanations, and external clinical validation.
