
from pathlib import Path

import pandas as pd


def generate_recommendations():

    # Load billing and anomaly detection datasets
    billing_file = "data/raw/aws_billing_data.csv"
    anomaly_file = "data/processed/anomaly_detection_results.csv"

    df = pd.read_csv(billing_file)
    anomaly_df = pd.read_csv(anomaly_file)

    recommendations = []

    total_cost = df["cost_usd"].sum()

    # Rule 1: Identify high-cost cloud services
    service_cost = df.groupby("service")["cost_usd"].sum()

    for service, cost in service_cost.items():

        cost_share = (cost / total_cost) * 100

        if cost_share >= 20:

            estimated_savings = cost * 0.10

            recommendations.append({
                "service": service,
                "region": "All Regions",
                "current_spending_usd": round(cost, 2),
                "identified_issue": (
                    f"High spending: {cost_share:.2f}% "
                    "of total cloud expenditure"
                ),
                "suggested_optimization": (
                    "Review resource allocation, instance sizing, "
                    "and service usage."
                ),
                "estimated_savings_usd": round(
                    estimated_savings, 2
                ),
                "recommendation_type": "High Service Cost"
            })

    # Rule 2: Identify unusually high usage records
    usage_threshold = df["usage_quantity"].quantile(0.95)

    high_usage = df[df["usage_quantity"] > usage_threshold]

    for _, row in high_usage.groupby(
        ["service", "region"]
    ).agg({
        "usage_quantity": "max",
        "cost_usd": "sum"
    }).reset_index().iterrows():

        estimated_savings = row["cost_usd"] * 0.05

        recommendations.append({
            "service": row["service"],
            "region": row["region"],
            "current_spending_usd": round(row["cost_usd"], 2),
            "identified_issue": (
                "Usage exceeds the 95th percentile threshold"
            ),
            "suggested_optimization": (
                "Review usage patterns and check for "
                "unnecessary resource consumption."
            ),
            "estimated_savings_usd": round(
                estimated_savings, 2
            ),
            "recommendation_type": "High Usage"
        })

    # Rule 3: Review model-flagged anomalies
    anomalies = anomaly_df[
        anomaly_df["anomaly_status"] == "Anomaly"
    ]

    anomaly_groups = anomalies.groupby(
        ["service", "region"]
    ).agg({
        "cost_usd": "sum",
        "anomaly_status": "count"
    }).reset_index()

    for _, row in anomaly_groups.iterrows():

        recommendations.append({
            "service": row["service"],
            "region": row["region"],
            "current_spending_usd": round(row["cost_usd"], 2),
            "identified_issue": (
                f"{int(row['anomaly_status'])} "
                "model-flagged unusual billing records"
            ),
            "suggested_optimization": (
                "Investigate unusual billing records "
                "and verify resource usage."
            ),
            "estimated_savings_usd": 0.0,
            "recommendation_type": "Anomaly Review"
        })

    # Create recommendations DataFrame
    recommendations_df = pd.DataFrame(recommendations)

    # Save recommendations
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "optimization_recommendations.csv"

    recommendations_df.to_csv(output_file, index=False)

    # Display summary
    print("\nCLOUD COST OPTIMIZATION RECOMMENDATIONS")
    print("---------------------------------------")
    print("Total recommendations:", len(recommendations_df))

    print("\nRecommendations by type:")
    print(
        recommendations_df["recommendation_type"]
        .value_counts()
    )

    print(
        "\nTotal illustrative potential savings: $",
        round(
            recommendations_df["estimated_savings_usd"].sum(),
            2
        )
    )

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    generate_recommendations()
