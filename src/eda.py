from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import load_and_clean_data

BASE_DIR = Path(__file__).resolve().parent.parent
EDA_PLOTS_DIR = BASE_DIR / "plots" / "eda"


def run_eda():
    """Generate exploratory data analysis visualizations for the UCI Cleveland dataset."""
    df = load_and_clean_data()
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Target class distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="target", hue="target", palette="Set2", legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Heart Disease (0)", "Heart Disease (1)"])
    plt.title("Target Class Distribution")
    plt.xlabel("Target Class")
    plt.ylabel("Patient Count")
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "target_distribution.png", dpi=150)
    plt.close()

    # 2. Age distribution
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="age", hue="target", kde=True, bins=20, palette="Set1")
    plt.title("Age Distribution by Heart Disease Status")
    plt.xlabel("Age (years)")
    plt.ylabel("Count")
    plt.legend(title="Heart Disease", labels=["Yes (1)", "No (0)"])
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "age_distribution.png", dpi=150)
    plt.close()

    # 3. Sex vs Target distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="sex", hue="target", palette="Set2")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Female (0)", "Male (1)"])
    plt.title("Sex Distribution vs. Heart Disease")
    plt.xlabel("Sex")
    plt.ylabel("Count")
    plt.legend(title="Target", labels=["No Disease (0)", "Heart Disease (1)"])
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "sex_vs_target.png", dpi=150)
    plt.close()

    # 4. Chest Pain Type vs Target
    plt.figure(figsize=(7, 4))
    ax = sns.countplot(data=df, x="cp", hue="target", palette="Set2")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([
        "1: Typical Angina",
        "2: Atypical Angina",
        "3: Non-Anginal",
        "4: Asymptomatic",
    ], rotation=12)
    plt.title("Chest Pain Type vs. Heart Disease")
    plt.xlabel("Chest Pain Type (cp)")
    plt.ylabel("Count")
    plt.legend(title="Target", labels=["No Disease (0)", "Heart Disease (1)"])
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "cp_vs_target.png", dpi=150)
    plt.close()

    # 5. Cholesterol & Resting BP distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["chol"], kde=True, bins=25, color="teal", ax=axes[0])
    axes[0].set_title("Serum Cholesterol Distribution")
    axes[0].set_xlabel("Cholesterol (mg/dl)")
    axes[0].set_ylabel("Count")

    sns.histplot(df["trestbps"], kde=True, bins=20, color="coral", ax=axes[1])
    axes[1].set_title("Resting Blood Pressure Distribution")
    axes[1].set_xlabel("Resting BP (mm Hg)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "chol_trestbps_distribution.png", dpi=150)
    plt.close()

    # 6. Max Heart Rate vs Target
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="target", y="thalach", hue="target", palette="Set2", legend=False)
    plt.xticks([0, 1], ["No Heart Disease (0)", "Heart Disease (1)"])
    plt.title("Maximum Heart Rate (thalach) by Heart Disease Status")
    plt.xlabel("Target Class")
    plt.ylabel("Max Heart Rate Achieved (bpm)")
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "thalach_vs_target.png", dpi=150)
    plt.close()

    # 7. Correlation heatmap
    plt.figure(figsize=(12, 9))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Clinical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(EDA_PLOTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_eda()
    print(f"EDA plots generated in {EDA_PLOTS_DIR}")
