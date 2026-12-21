from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/aws_billing_data.csv")

df["billing_date"] = pd.to_datetime(df["billing_date"])

# Output folder
output_dir = Path("screenshots")
output_dir.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Daily expenditure trend
daily_cost = df.groupby("billing_date")["cost_usd"].sum()

plt.figure(figsize=(12, 5))
sns.lineplot(x=daily_cost.index, y=daily_cost.values)
plt.title("Daily AWS Cloud Expenditure")
plt.xlabel("Billing Date")
plt.ylabel("Cost (USD)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "daily_cost_trend.png")
plt.close()

# 2. Service-wise cost distribution
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="service", y="cost_usd")
plt.title("Cost Distribution by AWS Service")
plt.xlabel("AWS Service")
plt.ylabel("Cost (USD)")
plt.tight_layout()
plt.savefig(output_dir / "service_cost_distribution.png")
plt.close()

# 3. Service-region heatmap
pivot_table = df.pivot_table(
    values="cost_usd",
    index="service",
    columns="region",
    aggfunc="sum"
)

plt.figure(figsize=(10, 6))
sns.heatmap(
    pivot_table,
    annot=True,
    fmt=".0f",
    cmap="YlOrRd"
)
plt.title("AWS Service Cost by Region")
plt.xlabel("AWS Region")
plt.ylabel("AWS Service")
plt.tight_layout()
plt.savefig(output_dir / "service_region_heatmap.png")
plt.close()

print("ADVANCED EDA COMPLETED")
print("\nGenerated charts:")
print("1. daily_cost_trend.png")
print("2. service_cost_distribution.png")
print("3. service_region_heatmap.png")

print("\nService-region expenditure:")
print(pivot_table.round(2))
