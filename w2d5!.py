import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(csv_path: str = "titanic.csv") -> pd.DataFrame:
    """Load Titanic dataset from a local CSV, or fall back to a small sample."""
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    # Fallback sample dataset so the script can still execute offline/in Chaquopy
    return pd.DataFrame({
        "Survived": [0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0],
        "Pclass": ["3", "1", "3", "1", "3", "2", "3", "2", "1", "3", "2", "1"],
        "Sex": ["male", "female", "female", "female", "male", "male", "male", "female", "female", "male", "female", "male"],
        "Age": ["22", "38", "26", "35", "35", None, "54", "2", "27", "14", "4", "58"],
        "Fare": ["7.25", "71.28", "7.92", "53.10", "8.05", "13.00", "51.86", "21.07", "11.13", "30.07", "16.70", "26.55"],
        "Embarked": ["S", "C", "S", "S", "S", "S", "S", "S", "C", "C", "S", None],
    })


def clean_numeric_series(s: pd.Series) -> pd.Series:
    """Strip common text noise (commas/currency/spaces) and convert to float."""
    cleaned = (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
    )
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "N/A": np.nan, "?": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def plot_eda(df: pd.DataFrame, out_dir: str = "plots") -> None:
    """Generate basic Matplotlib plots without requiring seaborn."""
    os.makedirs(out_dir, exist_ok=True)

    if "Age" in df.columns:
        plt.figure(figsize=(6, 4))
        plt.hist(df["Age"].dropna(), bins=10, edgecolor="black")
        plt.title("Age Distribution")
        plt.xlabel("Age")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "age_hist.png"))
        plt.close()

    if "Survived" in df.columns and "Sex" in df.columns:
        rates = df.groupby("Sex", dropna=False)["Survived"].mean()
        plt.figure(figsize=(6, 4))
        plt.bar(rates.index.astype(str), rates.values)
        plt.title("Survival Rate by Sex")
        plt.xlabel("Sex")
        plt.ylabel("Survival Rate")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "survival_by_sex.png"))
        plt.close()


def main() -> None:
    df = load_data("titanic.csv")

    # Normalize column names if a Kaggle CSV uses lowercase
    rename_map = {
        "survived": "Survived",
        "pclass": "Pclass",
        "sex": "Sex",
        "age": "Age",
        "fare": "Fare",
        "embarked": "Embarked",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    target_col = "Survived"
    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}'. Available: {list(df.columns)}")

    df = df.dropna(subset=[target_col]).copy()
    y = clean_numeric_series(df[target_col]).astype(int)

    num_cols = [c for c in ["Pclass", "Age", "Fare"] if c in df.columns]
    cat_cols = [c for c in ["Sex", "Embarked"] if c in df.columns]

    for col in num_cols:
        df[col] = clean_numeric_series(df[col])

    for col in cat_cols:
        df[col] = df[col].astype(str).replace({"nan": np.nan, "None": np.nan})

    plot_eda(df.assign(**{target_col: y}))

    feature_cols = num_cols + cat_cols
    X = df[feature_cols].copy()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000)),
    ])

    stratify_y = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds, zero_division=0))

    joblib.dump(model, "titanic_model.joblib")
    print("Saved model to titanic_model.joblib")


if __name__ == "__main__":
    main()