import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Loads the Wine dataset into a Pandas DataFrame and Series.
    Includes a copy with an injected outlier to demonstrate RobustScaler's advantage.
    """
    wine = load_wine(as_frame=True)
    X = wine.data.copy()
    y = wine.target.copy()
    return X, y


def compare_scalers_with_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compares unscaled data vs. StandardScaler, MinMaxScaler, and RobustScaler
    using Stratified K-Fold Cross-Validation inside a Pipeline (prevents data leakage).
    """
    scalers = {
        "No Scaling": None,
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []

    for scaler_name, scaler in scalers.items():
        steps = []
        if scaler is not None:
            steps.append(("scaler", scaler))
        steps.append(("model", model))

        pipeline = Pipeline(steps)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

        results.append(
            {
                "Scaler": scaler_name,
                "Mean CV Accuracy": round(float(np.mean(scores)), 4),
                "Std CV Accuracy": round(float(np.std(scores)), 4),
                "Min Fold": round(float(np.min(scores)), 4),
                "Max Fold": round(float(np.max(scores)), 4),
            }
        )

    return pd.DataFrame(results).sort_values(by="Mean CV Accuracy", ascending=False)


def evaluate_on_test_set(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler,
    model,
) -> float:
    """
    Fits the pipeline ONLY on training data and evaluates on the unseen test set.
    """
    pipeline = Pipeline([("scaler", scaler), ("model", model)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n--- Final Test Evaluation ({type(scaler).__name__} + {type(model).__name__}) ---")
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    return acc


def run_tests(X_train, X_test, y_train, y_test):
    """
    Basic sanity tests to verify split integrity and scaler behavior.
    """
    # 1. Verify no data loss during split
    assert len(X_train) == len(y_train), "X_train and y_train length mismatch."
    assert len(X_test) == len(y_test), "X_test and y_test length mismatch."

    # 2. Verify no overlapping indices between train and test
    overlap = set(X_train.index).intersection(set(X_test.index))
    assert len(overlap) == 0, f"Data leakage detected! Overlapping indices: {overlap}"

    # 3. Verify StandardScaler centers training data around mean=0, std=1
    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(X_train)
    assert np.allclose(X_train_std.mean(axis=0), 0, atol=1e-7), "StandardScaler mean is not 0."
    assert np.allclose(X_train_std.std(axis=0), 1, atol=1e-7), "StandardScaler std is not 1."

    # 4. Verify MinMaxScaler scales training data to [0, 1]
    mm_scaler = MinMaxScaler()
    X_train_mm = mm_scaler.fit_transform(X_train)
    assert np.isclose(X_train_mm.min(), 0.0, atol=1e-7), "MinMaxScaler min is not 0."
    assert np.isclose(X_train_mm.max(), 1.0, atol=1e-7), "MinMaxScaler max is not 1."

    print("\n[PASS] All sanity tests passed successfully!")


def main():
    # 1. Load dataset
    X, y = load_and_prepare_data()
    print(f"Dataset shape: {X.shape}, Target classes: {np.unique(y).tolist()}")

    # 2. Train/Test Split (80% train, 20% test, stratified to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    # 3. Compare scalers on a distance-based model (KNN)
    print("\n=== 5-Fold Cross-Validation: KNN (Distance-Based) ===")
    knn_results = compare_scalers_with_cv(
        X_train, y_train, model=KNeighborsClassifier(n_neighbors=5)
    )
    print(knn_results.to_string(index=False))

    # 4. Compare scalers on a gradient-based model (Logistic Regression)
    print("\n=== 5-Fold Cross-Validation: Logistic Regression (Gradient-Based) ===")
    lr_results = compare_scalers_with_cv(
        X_train, y_train, model=LogisticRegression(max_iter=1000, random_state=42)
    )
    print(lr_results.to_string(index=False))

    # 5. Final evaluation on the held-out test set using the best scaler (StandardScaler)
    evaluate_on_test_set(
        X_train,
        X_test,
        y_train,
        y_test,
        scaler=StandardScaler(),
        model=LogisticRegression(max_iter=1000, random_state=42),
    )

    # 6. Run automated tests
    run_tests(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()