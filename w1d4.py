import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

out_dir = "/storage/emulated/0/Download"
os.makedirs(out_dir, exist_ok=True)

# Recreate the dataset from Task 1
np.random.seed(42)
data = {
    "student_id": range(101, 131),
    "department": np.random.choice(
        ["CS", "Physics", "Math", "Electronics"], size=30
    ),
    "study_hours": np.round(np.random.uniform(1.0, 10.0, size=30), 1),
    "exam_score": np.round(np.random.normal(72, 14, size=30), 1),
    "attendance_pct": np.round(np.random.uniform(55, 100, size=30), 1),
}

df = pd.DataFrame(data)
df.loc[2, "exam_score"] = np.nan
df.loc[7, "exam_score"] = np.nan
df.loc[14, "attendance_pct"] = np.nan
df.loc[21, "exam_score"] = 145.0

sns.set_theme(style="whitegrid")
numeric_cols = ["study_hours", "exam_score", "attendance_pct"]

# 1. Distribution of each numeric column
for col in numeric_cols:
  plt.figure(figsize=(6, 4))
  sns.histplot(df[col].dropna(), bins=8, kde=True, color="steelblue")
  plt.title(f"Distribution of {col}")
  plt.xlabel(col)
  plt.ylabel("Count")
  plt.tight_layout()
  plt.savefig(os.path.join(out_dir, f"dist_{col}.png"), dpi=150)
  plt.show()
  plt.close()

# 2. Correlation heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(
    df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1
)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"), dpi=150)
plt.show()
plt.close()

# 3. Top-10 category counts
top_10 = df["department"].value_counts().head(10)
plt.figure(figsize=(6, 4))
sns.barplot(x=top_10.values, y=top_10.index, palette="viridis")
plt.title("Top 10 Categories: department")
plt.xlabel("Count")
plt.ylabel("department")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "top10_department.png"), dpi=150)
plt.show()
plt.close()

print("Saved all Task 2 graphs to Download folder!")