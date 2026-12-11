import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Load dataset into a Pandas DataFrame
# Replace this URL or path if a specific dataset is assigned in your lesson
data_url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"
df = pd.read_csv(data_url)

# Inspect dataset shape, column data types, missing values, and first 5 rows
print("Initial shape:", df.shape)
print("Data types:\n", df.dtypes)
print("Missing values per column:\n", df.isnull().sum())
print("First 5 rows:\n", df.head())

# 2. Clean data: remove exact duplicates and standardize text columns
cleaned_df = df.drop_duplicates().copy()

num_cols = cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = cleaned_df.select_dtypes(exclude=[np.number]).columns.tolist()

for col in cat_cols:
    cleaned_df[col] = cleaned_df[col].astype(str).str.strip()

# Impute missing numeric values with median and categorical values with most frequent value
if len(num_cols) > 0:
    num_imputer = SimpleImputer(strategy="median")
    cleaned_df[num_cols] = num_imputer.fit_transform(cleaned_df[num_cols])

if len(cat_cols) > 0:
    cat_imputer = SimpleImputer(strategy="most_frequent")
    cleaned_df[cat_cols] = cat_imputer.fit_transform(cleaned_df[cat_cols])

# Scale numeric columns to inspect standardized feature distribution
scaler = StandardScaler()
scaled_num = scaler.fit_transform(cleaned_df[num_cols])
scaled_df = pd.DataFrame(scaled_num, columns=[f"{c}_scaled" for c in num_cols])

# 3. Run validation checks and print cleaned inspection summary
assert cleaned_df.shape[0] > 0, "Cleaned dataset must have rows"
assert cleaned_df.isnull().sum().sum() == 0, "No missing values should remain after cleaning"

print("Cleaned shape:", cleaned_df.shape)
print("Remaining missing values:", int(cleaned_df.isnull().sum().sum()))
print("Summary statistics:\n", cleaned_df.describe(include="all"))
print("Scaled numeric preview:\n", scaled_df.head())
