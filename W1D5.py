"""
W1D5: Data Visualisation - Matplotlib & Seaborn
Covers distributions, correlations, and trends for Exploratory Data Analysis (EDA)
using NumPy, Pandas, Scikit-Learn, Matplotlib, and Seaborn.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Set consistent visual styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120

OUTPUT_DIR = Path("outputs/w1d5_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_or_generate_data(csv_path: str = "data.csv") -> pd.DataFrame:
    """Load dataset from CSV if available; otherwise generate a sample EDA dataset."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path)
        print(f"Loaded dataset from '{csv_path}' with shape {df.shape}.")
        return df

    rng = np.random.default_rng(42)
    n_samples = 250
    dates = pd.date_range(start="2026-01-01", periods=n_samples, freq="D")

    # Trend + seasonal wave + noise
    trend = np.linspace(50, 120, n_samples)
    seasonality = 12 * np.sin(np.linspace(0, 6 * np.pi, n_samples))
    feature_a = trend + seasonality + rng.normal(0, 6, size=n_samples)
    feature_b = 0.75 * feature_a + rng.normal(10, 8, size=n_samples)
    feature_c = rng.exponential(scale=15.0, size=n_samples)
    category = rng.choice(["Group_A", "Group_B", "Group_C"], size=n_samples, p=[0.4, 0.35, 0.25])

    df = pd.DataFrame(
        {
            "date": dates,
            "feature_a": feature_a,
            "feature_b": feature_b,
            "skewed_feature_c": feature_c,
            "category": category,
        }
    )
    print(f"'{csv_path}' not found. Generated sample EDA dataset with shape {df.shape}.")
    return df


def plot_distributions(df: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Plot histograms with KDE curves to inspect feature distributions."""
    n_cols = len(numeric_cols)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, numeric_cols):
        sns.histplot(data=df, x=col, kde=True, bins=25, ax=ax, color="#2b6cb0")
        mean_val = np.mean(df[col])
        median_val = np.median(df[col])
        ax.axvline(mean_val, color="#c53030", linestyle="--", linewidth=1.2, label=f"Mean: {mean_val:.1f}")
        ax.axvline(median_val, color="#2f855a", linestyle=":", linewidth=1.4, label=f"Median: {median_val:.1f}")
        ax.set_title(f"Distribution of {col}")
        ax.legend()

    plt.tight_layout()
    save_path = OUTPUT_DIR / "01_distributions.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved distribution plot -> {save_path}")


def plot_correlations(df: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Plot a correlation heatmap and pair/scatter view for numerical features."""
    corr_matrix = df[numeric_cols].corr(method="pearson")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Correlation heatmap
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=axes[0],
    )
    axes[0].set_title("Feature Correlation Heatmap")

    # Right: Scatter + regression trend between top two numeric features
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        sns.regplot(
            data=df,
            x=x_col,
            y=y_col,
            ax=axes[1],
            scatter_kws={"alpha": 0.6, "s": 25},
            line_kws={"color": "#c53030", "linewidth": 2},
        )
        axes[1].set_title(f"{y_col} vs. {x_col} (Trend Fit)")

    plt.tight_layout()
    save_path = OUTPUT_DIR / "02_correlations.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved correlation plot -> {save_path}")


def plot_trends(df: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Plot trends over time (if 'date' exists) or across index/categories."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    target_col = numeric_cols[0]

    if "date" in df.columns:
        df_sorted = df.sort_values("date").copy()
        df_sorted["rolling_mean_14d"] = df_sorted[target_col].rolling(window=14, min_periods=1).mean()
        ax.plot(df_sorted["date"], df_sorted[target_col], alpha=0.5, label=f"Raw {target_col}")
        ax.plot(
            df_sorted["date"],
            df_sorted["rolling_mean_14d"],
            color="#1a365d",
            linewidth=2,
            label="14-Period Rolling Mean",
        )
        ax.set_xlabel("Date")
        ax.set_title(f"Trend Over Time: {target_col}")
    else:
        rolling = df[target_col].rolling(window=10, min_periods=1).mean()
        ax.plot(df.index, df[target_col], alpha=0.5, label=f"Raw {target_col}")
        ax.plot(df.index, rolling, color="#1a365d", linewidth=2, label="10-Step Rolling Mean")
        ax.set_xlabel("Index")
        ax.set_title(f"Trend Across Records: {target_col}")

    ax.set_ylabel(target_col)
    ax.legend()
    plt.tight_layout()
    save_path = OUTPUT_DIR / "03_trends.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved trend plot -> {save_path}")


def preview_scaled_stats(df: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Demonstrate Scikit-Learn scaling check before downstream ML modeling."""
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[numeric_cols])
    scaled_df = pd.DataFrame(scaled_array, columns=[f"{c}_scaled" for c in numeric_cols])
    print("\nScaled feature summary (mean ~ 0, std ~ 1):")
    print(scaled_df.describe().loc[["mean", "std"]].round(3))


def main() -> None:
    df = load_or_generate_data("data.csv")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found in dataset for EDA visualisations.")

    print("\nBasic summary statistics:")
    print(df[numeric_cols].describe().round(2))

    plot_distributions(df, numeric_cols)
    plot_correlations(df, numeric_cols)
    plot_trends(df, numeric_cols)
    preview_scaled_stats(df, numeric_cols)
    print("\nW1D5 EDA visualisation task completed successfully.")


if __name__ == "__main__":
    main()