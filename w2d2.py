import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer
from sklearn.feature_selection import SelectKBest, f_classif, chi2, RFE
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------
# 0. LOAD DATA
# ---------------------------------------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Select a subset of 6 numerical columns for clear plotting and RFE demonstration
selected_cols = [
    'mean radius', 'mean texture', 'mean perimeter',
    'mean area', 'mean smoothness', 'area error'
]
X_sub = X[selected_cols].copy()

# ---------------------------------------------------------
# TASK 1: FEATURE SCALING & DISTRIBUTION PLOTS
# ---------------------------------------------------------
scalers = {
    'Original': None,
    'StandardScaler': StandardScaler(),
    'MinMaxScaler': MinMaxScaler(),
    'RobustScaler': RobustScaler(),
    'Normalizer': Normalizer()
}

scaled_dfs = {}
for name, scaler in scalers.items():
    if scaler is None:
        scaled_dfs[name] = X_sub.copy()
    else:
        scaled_values = scaler.fit_transform(X_sub)
        scaled_dfs[name] = pd.DataFrame(scaled_values, columns=selected_cols)

# Plot Before vs After distributions for a feature with strong outliers ('area error')
feature_to_plot = 'area error'
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
fig.suptitle(
    f'Distribution Comparison for "{feature_to_plot}" Across Scalers',
    fontsize=14,
    fontweight='bold'
)

for idx, (name, df_scaled) in enumerate(scaled_dfs.items()):
    axes[idx].hist(df_scaled[feature_to_plot], bins=25, color='steelblue', edgecolor='black', alpha=0.8)
    axes[idx].set_title(name)
    axes[idx].set_xlabel('Scaled Value')
    if idx == 0:
        axes[idx].set_ylabel('Frequency')

plt.tight_layout()
# Save PNG as required by Deliverables
plt.savefig('scaler_distributions.png', dpi=300)
plt.close()
print("Saved 'scaler_distributions.png' successfully.\n")

# ---------------------------------------------------------
# TASK 2: SELECTKBEST (f_classif vs chi2)
# ---------------------------------------------------------
# chi2 requires non-negative values, so MinMaxScaler is used for a fair comparison
X_minmax = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns)

# 1. ANOVA F-value (f_classif)
selector_f = SelectKBest(score_func=f_classif, k=5)
selector_f.fit(X_minmax, y)
f_scores = pd.DataFrame({
    'Feature': X.columns,
    'f_classif_Score': selector_f.scores_
}).sort_values(by='f_classif_Score', ascending=False).reset_index(drop=True)
f_scores['f_Rank'] = f_scores.index + 1

# 2. Chi-Squared (chi2)
selector_chi2 = SelectKBest(score_func=chi2, k=5)
selector_chi2.fit(X_minmax, y)
chi2_scores = pd.DataFrame({
    'Feature': X.columns,
    'chi2_Score': selector_chi2.scores_
}).sort_values(by='chi2_Score', ascending=False).reset_index(drop=True)
chi2_scores['chi2_Rank'] = chi2_scores.index + 1

# Merge rankings for comparison
comparison_df = pd.merge(
    f_scores[['Feature', 'f_Rank', 'f_classif_Score']],
    chi2_scores[['Feature', 'chi2_Rank', 'chi2_Score']],
    on='Feature'
)

print("--- TASK 2: TOP 10 FEATURE RANKING COMPARISON (f_classif vs chi2) ---")
print(comparison_df.head(10).to_string(index=False))
print("\n")

# ---------------------------------------------------------
# TASK 3: RFE WITH LOGISTIC REGRESSION (TOP 5 FEATURES)
# ---------------------------------------------------------
X_std = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)

model = LogisticRegression(max_iter=1000, random_state=42)
rfe = RFE(estimator=model, n_features_to_select=5, step=1)
rfe.fit(X_std, y)

rfe_results = pd.DataFrame({
    'Feature': X.columns,
    'Selected': rfe.support_,
    'Elimination_Rank': rfe.ranking_
}).sort_values(by='Elimination_Rank')

print("--- TASK 3: RFE SELECTED TOP 5 FEATURES ---")
print(rfe_results[rfe_results['Selected'] == True].to_string(index=False))

print("\n--- TASK 3: ELIMINATED FEATURES LOG (First 10 eliminated) ---")
eliminated = rfe_results[rfe_results['Selected'] == False].sort_values(
    by='Elimination_Rank', ascending=False
)
for _, row in eliminated.head(10).iterrows():
    print(
        f"Eliminated: {row['Feature']:<25} | "
        f"RFE Rank: {row['Elimination_Rank']} (Low weight/redundant with stronger predictors)"
    )