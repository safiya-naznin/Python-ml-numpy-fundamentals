"""
W2D3: Handling Imbalanced Data — SMOTE
Stack: NumPy, Pandas, Scikit-Learn, imbalanced-learn
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from imblearn.over_sampling import SMOTE


def create_imbalanced_dataset(random_state: int = 42) -> pd.DataFrame:
    """Create a synthetic imbalanced binary classification dataset (90% vs 10%)."""
    X, y = make_classification(
        n_samples=2000,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_clusters_per_class=1,
        weights=[0.90, 0.10],
        flip_y=0.01,
        random_state=random_state,
    )

    feature_names = [f"feature_{i}" for i in range(1, X.shape[1] + 1)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    return df


def evaluate_model(model, X_test, y_test, label: str) -> dict:
    """Evaluate a trained classifier and print key metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"\n{'=' * 50}")
    print(f"Results: {label}")
    print(f"{'=' * 50}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    return {"label": label, "roc_auc": roc_auc}


def main():
    # 1. Load / generate data
    df = create_imbalanced_dataset(random_state=42)
    print("Initial Class Distribution:")
    print(df["target"].value_counts())

    X = df.drop(columns=["target"])
    y = df["target"]

    # 2. Split data BEFORE scaling or SMOTE to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Baseline model (trained on imbalanced data)
    baseline_model = LogisticRegression(random_state=42, max_iter=1000)
    baseline_model.fit(X_train_scaled, y_train)
    evaluate_model(baseline_model, X_test_scaled, y_test, "Baseline (Imbalanced)")

    # 5. Apply SMOTE ONLY on the training set
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

    print("\nClass Distribution AFTER SMOTE (Training Set Only):")
    print(pd.Series(y_train_resampled).value_counts())

    # 6. Train model on SMOTE-balanced data
    smote_model = LogisticRegression(random_state=42, max_iter=1000)
    smote_model.fit(X_train_resampled, y_train_resampled)
    evaluate_model(smote_model, X_test_scaled, y_test, "After SMOTE")

    # 7. Basic sanity tests
    assert X_train_resampled.shape[0] > X_train_scaled.shape[0], (
        "SMOTE should increase training sample count."
    )
    assert pd.Series(y_train_resampled).value_counts().nunique() == 1, (
        "Classes should be equally balanced after SMOTE."
    )
    print("\nAll sanity tests passed successfully!")


if __name__ == "__main__":
    main()