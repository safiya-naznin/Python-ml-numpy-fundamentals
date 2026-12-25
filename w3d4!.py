"""
W3D4: SVM & KNN — When to Use What
Compares Support Vector Machines (SVM) and K-Nearest Neighbors (KNN) across
datasets with different dimensionalities using pipelines, feature scaling,
hyperparameter tuning, timing metrics, and unit tests.
"""

import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def evaluate_model(name, pipeline, param_grid, X_train, X_test, y_train, y_test):
    """Tune hyperparameters with GridSearchCV and measure train/predict times."""
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)

    start_train = time.perf_counter()
    grid.fit(X_train, y_train)
    train_time = time.perf_counter() - start_train

    best_model = grid.best_estimator_

    start_pred = time.perf_counter()
    y_pred = best_model.predict(X_test)
    pred_time = time.perf_counter() - start_pred

    acc = accuracy_score(y_test, y_pred)

    return {
        "Model": name,
        "Best Params": grid.best_params_,
        "CV Accuracy": round(float(grid.best_score_), 4),
        "Test Accuracy": round(float(acc), 4),
        "Train Time (s)": round(train_time, 4),
        "Predict Time (s)": round(pred_time, 4),
        "Report": classification_report(y_test, y_pred),
        "Best Estimator": best_model,
    }


def run_comparison(dataset_name, X, y, verbose=True):
    """Run a scaled, cross-validated comparison between SVM and KNN."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(random_state=42)),
    ])
    svm_params = {
        "svm__C": [0.1, 1, 10],
        "svm__kernel": ["linear", "rbf"],
        "svm__gamma": ["scale", "auto"],
    }

    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    knn_params = {
        "knn__n_neighbors": [3, 5, 7, 11],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }

    svm_result = evaluate_model(
        "SVM", svm_pipeline, svm_params, X_train, X_test, y_train, y_test
    )
    knn_result = evaluate_model(
        "KNN", knn_pipeline, knn_params, X_train, X_test, y_train, y_test
    )

    summary_df = pd.DataFrame([
        {k: v for k, v in res.items() if k not in ("Report", "Best Estimator")}
        for res in (svm_result, knn_result)
    ])

    if verbose:
        print(f"\n{'=' * 72}")
        print(
            f"Dataset: {dataset_name} | "
            f"Samples: {X.shape[0]} | Features: {X.shape[1]}"
        )
        print(f"{'=' * 72}")
        print(summary_df.to_string(index=False))

    return summary_df, svm_result, knn_result


def run_tests():
    """Basic verification tests for the comparison pipelines."""
    iris = load_iris()
    summary_df, svm_res, knn_res = run_comparison(
        "Iris (Test)", iris.data, iris.target, verbose=False
    )

    assert len(summary_df) == 2, "Expected 2 rows (SVM and KNN)."
    assert svm_res["Test Accuracy"] >= 0.90, "SVM accuracy below 0.90 on Iris."
    assert knn_res["Test Accuracy"] >= 0.90, "KNN accuracy below 0.90 on Iris."
    assert isinstance(svm_res["Best Estimator"], Pipeline)
    assert isinstance(knn_res["Best Estimator"], Pipeline)
    print("All tests passed.")


def main():
    iris = load_iris()
    run_comparison("Iris (Low-Dimensional)", iris.data, iris.target)

    cancer = load_breast_cancer()
    run_comparison("Breast Cancer (High-Dimensional)", cancer.data, cancer.target)

    print("\n--- When to Use What ---")
    print("SVM: High-dimensional spaces, clear margin separation, fast inference.")
    print("KNN: Smaller datasets, simple baselines, lazy learning (no fit phase).")


if __name__ == "__main__":
    main()
    run_tests()