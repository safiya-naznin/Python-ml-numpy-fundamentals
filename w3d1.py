import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def load_dataset():
    """Load a real regression dataset (California Housing), with an offline fallback."""
    try:
        data = fetch_california_housing(as_frame=True)
        X = data.data
        y = data.target
        dataset_name = "California Housing"
    except Exception:
        X_arr, y_arr = make_regression(
            n_samples=2000, n_features=8, noise=15.0, random_state=42
        )
        cols = [f"feature_{i}" for i in range(X_arr.shape[1])]
        X = pd.DataFrame(X_arr, columns=cols)
        y = pd.Series(y_arr, name="target")
        dataset_name = "Synthetic Regression (fallback)"
    return X, y, dataset_name


def evaluate_predictions(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def main():
    X, y, dataset_name = load_dataset()
    print(f"Dataset: {dataset_name} | Shape: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Standardize features inside Pipelines so Ridge and Lasso penalties are fair
    models = {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Ridge (alpha=1.0)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]),
        "Lasso (alpha=0.05)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.05, max_iter=10000, random_state=42)),
        ]),
    }

    results = []
    predictions = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        predictions[name] = y_pred

        metrics = evaluate_predictions(y_test, y_pred)
        metrics["Model"] = name
        results.append(metrics)

        # Print coefficients for each model
        coefs = pipe.named_steps["model"].coef_
        intercept = pipe.named_steps["model"].intercept_
        coef_df = pd.DataFrame({
            "Feature": X.columns,
            "Coefficient": coefs,
        }).sort_values(by="Coefficient", key=abs, ascending=False)

        print(f"\n--- {name} (intercept={intercept:.4f}) ---")
        print(coef_df.to_string(index=False))

    # Comparison table for all 3 models
    results_df = pd.DataFrame(results)[["Model", "MSE", "RMSE", "MAE", "R2"]]
    print("\n=== Model Comparison Table ===")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Diagnostic plots for Linear Regression (Predicted vs Actual & Residuals)
    lr_pred = predictions["LinearRegression"]
    residuals = y_test - lr_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Predicted vs Actual
    axes[0].scatter(y_test, lr_pred, alpha=0.35, s=12)
    min_val = min(y_test.min(), lr_pred.min())
    max_val = max(y_test.max(), lr_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal")
    axes[0].set_title("Linear Regression: Predicted vs Actual")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Residuals vs Predicted
    axes[1].scatter(lr_pred, residuals, alpha=0.35, s=12)
    axes[1].axhline(0, color="r", linestyle="--", linewidth=2)
    axes[1].set_title("Linear Regression: Residuals vs Predicted")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("linear_regression_diagnostics.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()