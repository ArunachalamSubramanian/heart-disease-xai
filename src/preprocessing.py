from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "dataset" / "heart_disease.csv"
MODELS_DIR = BASE_DIR / "models"

FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal",
]
NUMERICAL_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_and_clean_data(file_path=DEFAULT_DATASET_PATH):
    """Load UCI Cleveland Heart Disease data, parse missing values, and binarize target."""
    columns = FEATURE_COLUMNS + ["target"]
    df = pd.read_csv(file_path, header=None, names=columns)

    # UCI Cleveland marks missing values as '?'
    df = df.replace("?", np.nan)
    for col in ["ca", "thal"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert multi-class target (0..4) into binary classification:
    # 0 = No Heart Disease, 1..4 = Heart Disease
    df["target"] = (df["target"] > 0).astype(int)
    return df


def preprocess_data(df, save_artifacts=True):
    """Split into train/test first, then fit imputation and scaling on training data only."""
    X = df[FEATURE_COLUMNS].copy()
    y = df["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_proc = X_train.copy()
    X_test_proc = X_test.copy()

    # Fit imputers strictly on training data to prevent data leakage
    ca_imputer = SimpleImputer(strategy="median")
    thal_imputer = SimpleImputer(strategy="most_frequent")

    X_train_proc[["ca"]] = ca_imputer.fit_transform(X_train_proc[["ca"]])
    X_test_proc[["ca"]] = ca_imputer.transform(X_test_proc[["ca"]])

    X_train_proc[["thal"]] = thal_imputer.fit_transform(X_train_proc[["thal"]])
    X_test_proc[["thal"]] = thal_imputer.transform(X_test_proc[["thal"]])

    # Fit StandardScaler strictly on training numerical features
    scaler = StandardScaler()
    X_train_scaled = X_train_proc.copy()
    X_test_scaled = X_test_proc.copy()

    X_train_scaled[NUMERICAL_COLS] = scaler.fit_transform(X_train_proc[NUMERICAL_COLS])
    X_test_scaled[NUMERICAL_COLS] = scaler.transform(X_test_proc[NUMERICAL_COLS])

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
        joblib.dump(
            {"ca_imputer": ca_imputer, "thal_imputer": thal_imputer, "scaler": scaler},
            MODELS_DIR / "preprocessing.pkl",
        )
        # Save scaled training background for accurate SHAP baseline in inference
        X_train_scaled.to_pickle(MODELS_DIR / "X_train_background.pkl")

    return X_train_scaled, X_test_scaled, y_train, y_test, X_train_proc


if __name__ == "__main__":
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test, _ = preprocess_data(df)
    print("Preprocessing completed successfully (leak-free).")
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train target counts:\n{y_train.value_counts().sort_index()}")
    print(f"Test target counts:\n{y_test.value_counts().sort_index()}")
