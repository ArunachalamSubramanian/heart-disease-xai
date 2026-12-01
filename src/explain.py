from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from preprocessing import load_and_clean_data, preprocess_data

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
SHAP_PLOTS_DIR = BASE_DIR / "plots" / "shap"


def generate_shap_explanations():
    """Generate global and local SHAP visualizations for the trained XGBoost model."""
    df = load_and_clean_data()
    X_train_scaled, X_test_scaled, y_train, y_test, _ = preprocess_data(
        df, save_artifacts=False
    )

    model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    SHAP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Use training set as background distribution for consistent Shapley explanations
    explainer = shap.Explainer(model, X_train_scaled)
    shap_values_obj = explainer(X_test_scaled)

    # 1. SHAP Summary (Beeswarm) Plot
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(shap_values_obj, show=False)
    plt.title("SHAP Summary (Beeswarm) Plot - XGBoost")
    plt.tight_layout()
    plt.savefig(SHAP_PLOTS_DIR / "shap_summary.png", bbox_inches="tight", dpi=150)
    plt.close()

    # 2. SHAP Bar Plot (Global Feature Importance)
    plt.figure(figsize=(9, 5))
    shap.plots.bar(shap_values_obj, show=False)
    plt.title("Global Feature Importance (Mean |SHAP Value|) - XGBoost")
    plt.tight_layout()
    plt.savefig(SHAP_PLOTS_DIR / "shap_bar.png", bbox_inches="tight", dpi=150)
    plt.close()

    # Save exact global mean |SHAP| values for reporting consistency
    mean_abs_shap = np.abs(shap_values_obj.values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"Feature": X_test_scaled.columns, "Mean_Abs_SHAP": mean_abs_shap}
    ).sort_values("Mean_Abs_SHAP", ascending=False)
    importance_df.to_csv(MODELS_DIR / "shap_feature_importance.csv", index=False)

    # 3. SHAP Waterfall Plot for the first patient in the test set (Local Explanation)
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_values_obj[0], show=False)
    plt.tight_layout()
    plt.savefig(SHAP_PLOTS_DIR / "shap_waterfall.png", bbox_inches="tight", dpi=150)
    plt.close()

    print("Top SHAP Global Feature Importances:")
    print(importance_df.to_string(index=False))


if __name__ == "__main__":
    generate_shap_explanations()
    print(f"SHAP plots generated in {SHAP_PLOTS_DIR}")
