import pandas as pd

# Load AWS billing dataset
file_path = "data/raw/aws_billing_data.csv"
df = pd.read_csv(file_path)

print("=" * 55)
print("EXPLORATORY DATA ANALYSIS - AWS CLOUD COST")
print("=" * 55)

# 1. Dataset information
print("\n1. DATASET INFORMATION")
print("Number of records:", len(df))
print("Number of columns:", len(df.columns))
print("\nColumn names:")
print(df.columns.tolist())

# 2. Statistical summary
print("\n2. STATISTICAL SUMMARY")
print(df[["usage_quantity", "unit_rate", "cost_usd"]].describe())

# 3. Total cloud expenditure
print("\n3. TOTAL CLOUD EXPENDITURE")
print("Total cost: $", round(df["cost_usd"].sum(), 2))
print("Average cost: $", round(df["cost_usd"].mean(), 2))
print("Maximum cost: $", round(df["cost_usd"].max(), 2))
print("Minimum cost: $", round(df["cost_usd"].min(), 2))

# 4. Service-wise expenditure
print("\n4. SERVICE-WISE EXPENDITURE")
service_cost = df.groupby("service")["cost_usd"].sum()
print(service_cost.sort_values(ascending=False).round(2))

# 5. Region-wise expenditure
print("\n5. REGION-WISE EXPENDITURE")
region_cost = df.groupby("region")["cost_usd"].sum()
print(region_cost.sort_values(ascending=False).round(2))

# 6. Monthly expenditure
print("\n6. MONTHLY EXPENDITURE")
df["billing_date"] = pd.to_datetime(df["billing_date"])

monthly_cost = (
    df.groupby(df["billing_date"].dt.to_period("M"))["cost_usd"]
    .sum()
)
print(monthly_cost.round(2))

# 7. Most expensive service
print("\n7. MOST EXPENSIVE AWS SERVICE")
print(service_cost.idxmax())

# 8. Most expensive region
print("\n8. MOST EXPENSIVE AWS REGION")
print(region_cost.idxmax())

print("\nEDA COMPLETED SUCCESSFULLY")
