from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from preprocessing import load_and_clean_data, preprocess_data

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"


def train_and_evaluate_models():
    """Train comparison models and XGBoost, evaluate metrics, and save plots/models."""
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test, _ = preprocess_data(df)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
    }

    results = {}
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    roc_fig, roc_ax = plt.subplots(figsize=(8, 6))

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "ROC-AUC": roc_auc,
        }

        slug = name.replace(" ", "_").lower()
        joblib.dump(model, MODELS_DIR / f"{slug}_model.pkl")

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        cm_fig, cm_ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Disease (0)", "Disease (1)"],
            yticklabels=["No Disease (0)", "Disease (1)"],
            ax=cm_ax,
        )
        cm_ax.set_title(f"{name} Confusion Matrix")
        cm_ax.set_ylabel("Actual")
        cm_ax.set_xlabel("Predicted")
        cm_fig.tight_layout()
        cm_fig.savefig(PLOTS_DIR / f"{slug}_cm.png", dpi=150)
        plt.close(cm_fig)

    # Finalize ROC comparison plot
    roc_ax.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.500)")
    roc_ax.set_xlabel("False Positive Rate")
    roc_ax.set_ylabel("True Positive Rate")
    roc_ax.set_title("ROC Curve Comparison Across Models")
    roc_ax.legend(loc="lower right")
    roc_fig.tight_layout()
    roc_fig.savefig(PLOTS_DIR / "roc_curve_comparison.png", dpi=150)
    plt.close(roc_fig)

    # Save results table
    results_df = pd.DataFrame(results).T
    results_df.to_csv(MODELS_DIR / "model_comparison.csv")

    # Generate Model Comparison Bar Chart
    melted = results_df.reset_index().melt(
        id_vars="index", var_name="Metric", value_name="Score"
    )
    melted.rename(columns={"index": "Model"}, inplace=True)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.ylim(0, 1.08)
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metric")
    plt.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    best_by_f1 = results_df["F1-score"].idxmax()
    best_by_auc = results_df["ROC-AUC"].idxmax()
    print("Model Evaluation Results:")
    print(results_df.round(4))
    print(f"\nBest model by F1-score: {best_by_f1} ({results_df.loc[best_by_f1, 'F1-score']:.4f})")
    print(f"Best model by ROC-AUC:  {best_by_auc} ({results_df.loc[best_by_auc, 'ROC-AUC']:.4f})")


if __name__ == "__main__":
    train_and_evaluate_models()
