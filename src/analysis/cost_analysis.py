from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    df = pd.read_csv("data/raw/aws_billing_data.csv")

    output_dir = Path("screenshots")
    output_dir.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid")

    # Chart 1: Cost by AWS service
    service_cost = df.groupby("service")["cost_usd"].sum().sort_values(
        ascending=False
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(x=service_cost.index, y=service_cost.values)
    plt.title("Total Cloud Cost by AWS Service")
    plt.xlabel("AWS Service")
    plt.ylabel("Total Cost (USD)")
    plt.tight_layout()
    plt.savefig(output_dir / "cost_by_service.png")
    plt.close()

    # Chart 2: Monthly cloud expenditure
    df["billing_date"] = pd.to_datetime(df["billing_date"])
    monthly_cost = df.groupby(
        df["billing_date"].dt.to_period("M")
    )["cost_usd"].sum()

    plt.figure(figsize=(12, 5))
    monthly_cost.index = monthly_cost.index.astype(str)
    sns.lineplot(x=monthly_cost.index, y=monthly_cost.values, marker="o")
    plt.title("Monthly AWS Cloud Expenditure")
    plt.xlabel("Month")
    plt.ylabel("Total Cost (USD)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_cost.png")
    plt.close()

    # Chart 3: Cost by AWS region
    region_cost = df.groupby("region")["cost_usd"].sum().sort_values(
        ascending=False
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(x=region_cost.index, y=region_cost.values)
    plt.title("Cloud Cost by AWS Region")
    plt.xlabel("AWS Region")
    plt.ylabel("Total Cost (USD)")
    plt.tight_layout()
    plt.savefig(output_dir / "cost_by_region.png")
    plt.close()

    # Chart 4: Distribution of billing costs
    plt.figure(figsize=(9, 5))
    sns.histplot(df["cost_usd"], bins=30, kde=True)
    plt.title("Distribution of Individual Billing Costs")
    plt.xlabel("Cost (USD)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "cost_distribution.png")
    plt.close()

    print("COST ANALYSIS COMPLETED")
    print("\nTotal expenditure by service:")
    print(service_cost.round(2))

    print("\nMonthly expenditure:")
    print(monthly_cost.round(2))

    print("\nCharts saved in screenshots/")


if __name__ == "__main__":
    main()
