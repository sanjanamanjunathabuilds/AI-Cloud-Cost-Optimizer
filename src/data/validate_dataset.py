import pandas as pd

file_path = "data/raw/aws_billing_data.csv"

df = pd.read_csv(file_path)

print("=" * 50)
print("AWS BILLING DATA VALIDATION")
print("=" * 50)

print("\n1. Dataset dimensions:")
print(df.shape)

print("\n2. Missing values:")
print(df.isnull().sum())

print("\n3. Duplicate records:")
print(df.duplicated().sum())

print("\n4. Negative costs:")
print((df["cost_usd"] < 0).sum())

print("\n5. Invalid usage quantities:")
print((df["usage_quantity"] <= 0).sum())

print("\n6. AWS service distribution:")
print(df["service"].value_counts())

print("\n7. Total cost by service:")
print(df.groupby("service")["cost_usd"].sum().round(2))

print("\n8. Overall statistics:")
print(df[["usage_quantity", "cost_usd"]].describe())

print("\nVALIDATION COMPLETED")
