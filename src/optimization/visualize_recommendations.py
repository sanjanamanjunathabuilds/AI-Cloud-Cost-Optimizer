
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_recommendations():

    # Load datasets
    billing_df = pd.read_csv(
        "data/raw/aws_billing_data.csv"
    )

    recommendations_df = pd.read_csv(
        "data/processed/optimization_recommendations.csv"
    )

    output_dir = Path("screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # Chart 1: Cloud cost by service
    service_cost = (
        billing_df.groupby("service")["cost_usd"]
        .sum()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=service_cost.index,
        y=service_cost.values
    )

    plt.title("Cloud Cost by Service")
    plt.xlabel("Cloud Service")
    plt.ylabel("Total Cost (USD)")
    plt.tight_layout()

    plt.savefig(
        output_dir / "optimization_by_service.png",
        dpi=300
    )

    plt.close()

    # Chart 2: Estimated savings by recommendation type
    savings = (
        recommendations_df.groupby("recommendation_type")[
            "estimated_savings_usd"
        ].sum().sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        x=savings.index,
        y=savings.values
    )

    plt.title("Estimated Potential Savings by Recommendation")
    plt.xlabel("Recommendation Type")
    plt.ylabel("Estimated Savings (USD)")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        output_dir / "potential_savings.png",
        dpi=300
    )

    plt.close()

    # Chart 3: Recommendation count
    recommendation_counts = (
        recommendations_df["recommendation_type"]
        .value_counts()
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=recommendation_counts.index,
        y=recommendation_counts.values
    )

    plt.title("Optimization Recommendations Summary")
    plt.xlabel("Recommendation Type")
    plt.ylabel("Number of Recommendations")
    plt.tight_layout()

    plt.savefig(
        output_dir / "recommendation_summary.png",
        dpi=300
    )

    plt.close()

    print("\nOPTIMIZATION VISUALIZATIONS COMPLETED")
    print("-------------------------------------")
    print("1. screenshots/optimization_by_service.png")
    print("2. screenshots/potential_savings.png")
    print("3. screenshots/recommendation_summary.png")


if __name__ == "__main__":
    visualize_recommendations()
