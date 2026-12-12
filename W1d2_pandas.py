import os
import pandas as pd

# 1. Load a real Indian dataset (CSV) into a Pandas DataFrame
# Replace this URL or local file path with your preferred Indian CSV dataset
csv_url = "https://raw.githubusercontent.com/datasets/population/master/data/population.csv"
df = pd.read_csv(csv_url)

# Filter rows for India to work with an Indian dataset subset
india_df = df[df["Country Name"] == "India"].copy()

# Inspect DataFrame dimensions, column data types, and first 10 rows
print("Shape:", india_df.shape)
print("Dtypes:\n", india_df.dtypes)
print("First 10 rows:\n", india_df.head(10))

# 2. Filter: select records from year 2000 onwards with positive values
filtered_df = india_df[(india_df["Year"] >= 2000) & (india_df["Value"] > 0)].copy()
filtered_df["Decade"] = (filtered_df["Year"] // 10) * 10

# Groupby: calculate mean, total, and record count grouped by Decade
grouped_df = filtered_df.groupby("Decade", as_index=False)["Value"].agg(
    mean_value="mean",
    total_value="sum",
    record_count="count"
)
print("Grouped by decade:\n", grouped_df)

# Merge: join with a lookup table containing human-readable decade labels
decade_labels = pd.DataFrame({
    "Decade": [2000, 2010, 2020],
    "Period": ["2000s", "2010s", "2020s"]
})
merged_df = pd.merge(grouped_df, decade_labels, on="Decade", how="left")
print("Merged DataFrame:\n", merged_df)

# Pivot table: summarize mean value across Decade rows and Country Code columns
pivot_df = filtered_df.pivot_table(
    values="Value",
    index="Decade",
    columns="Country Code",
    aggfunc="mean"
)
print("Pivot table:\n", pivot_df)

# 3. Export cleaned DataFrame to CSV and Parquet, then compare file sizes
csv_output = "cleaned_india_data.csv"
parquet_output = "cleaned_india_data.parquet"

merged_df.to_csv(csv_output, index=False)

try:
    merged_df.to_parquet(parquet_output, index=False)
    csv_size = os.path.getsize(csv_output)
    parquet_size = os.path.getsize(parquet_output)
    print(f"CSV size: {csv_size} bytes")
    print(f"Parquet size: {parquet_size} bytes")
    print(f"Size difference (CSV - Parquet): {csv_size - parquet_size} bytes")
except Exception as e:
    print("Parquet export requires pyarrow or fastparquet:", e)
    print(f"CSV size: {os.path.getsize(csv_output)} bytes")