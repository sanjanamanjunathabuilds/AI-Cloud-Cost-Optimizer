from pathlib import Path

import pandas as pd

# Load original billing data
df = pd.read_csv("data/raw/aws_billing_data.csv")

# Convert billing date
df["billing_date"] = pd.to_datetime(df["billing_date"])

# Extract date features
df["day"] = df["billing_date"].dt.day
df["month"] = df["billing_date"].dt.month
df["year"] = df["billing_date"].dt.year
df["quarter"] = df["billing_date"].dt.quarter
df["day_of_week"] = df["billing_date"].dt.day_of_week
df["is_weekend"] = (
    df["billing_date"].dt.day_of_week >= 5
).astype(int)

# Encode categorical columns
df_encoded = pd.get_dummies(
    df,
    columns=["service", "region"],
    dtype=int
)

# Save record-level feature dataset
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

df_encoded.to_csv(
    output_dir / "billing_features.csv",
    index=False
)

# Aggregate costs by day
daily_cost = df.groupby("billing_date").agg(
    total_cost=("cost_usd", "sum"),
    average_cost=("cost_usd", "mean"),
    record_count=("cost_usd", "count")
).reset_index()

# Add date features to daily dataset
daily_cost["day"] = daily_cost["billing_date"].dt.day
daily_cost["month"] = daily_cost["billing_date"].dt.month
daily_cost["year"] = daily_cost["billing_date"].dt.year
daily_cost["quarter"] = daily_cost["billing_date"].dt.quarter
daily_cost["day_of_week"] = daily_cost["billing_date"].dt.day_of_week
daily_cost["is_weekend"] = (
    daily_cost["day_of_week"] >= 5
).astype(int)

# Save daily dataset for forecasting preparation
daily_cost.to_csv(
    output_dir / "daily_cost_dataset.csv",
    index=False
)

print("=" * 50)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 50)

print("\nRecord-level feature dataset:")
print(df_encoded.head())

print("\nDaily cost dataset:")
print(daily_cost.head())

print("\nRecord-level dataset shape:", df_encoded.shape)
print("Daily dataset shape:", daily_cost.shape)

print("\nFiles saved:")
print("data/processed/billing_features.csv")
print("data/processed/daily_cost_dataset.csv")
