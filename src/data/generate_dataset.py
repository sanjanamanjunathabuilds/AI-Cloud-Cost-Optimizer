
from pathlib import Path

import numpy as np
import pandas as pd


def generate_billing_data(number_of_records=3000, seed=42):
    """Generate simulated AWS billing records."""

    rng = np.random.default_rng(seed)

    services = ["EC2", "S3", "RDS", "Lambda"]
    regions = [
        "us-east-1",
        "us-west-2",
        "ap-south-1",
        "eu-west-1"
    ]

    service = rng.choice(
        services,
        size=number_of_records,
        p=[0.40, 0.25, 0.20, 0.15]
    )

    dates = rng.choice(
        pd.date_range("2026-01-01", "2026-12-01", freq="D"),
        size=number_of_records
    )

    usage = rng.uniform(1, 500, number_of_records)

    region = rng.choice(regions, size=number_of_records)

    unit_rate = np.select(
        [
            service == "EC2",
            service == "S3",
            service == "RDS",
            service == "Lambda"
        ],
        [0.12, 0.025, 0.18, 0.00002]
    )

    cost = usage * unit_rate + rng.uniform(
        0.01, 2.0, number_of_records
    )

    df = pd.DataFrame({
        "billing_date": dates,
        "service": service,
        "region": region,
        "usage_quantity": usage.round(2),
        "unit_rate": unit_rate,
        "cost_usd": cost.round(4)
    })

    df["month"] = pd.to_datetime(
        df["billing_date"]
    ).dt.month

    df["year"] = pd.to_datetime(
        df["billing_date"]
    ).dt.year

    return df


def main():
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_billing_data()

    output_file = output_dir / "aws_billing_data.csv"
    df.to_csv(output_file, index=False)

    print("=" * 50)
    print("AWS BILLING DATA GENERATED SUCCESSFULLY")
    print("=" * 50)

    print("Total records:", len(df))
    print("Total simulated cost: $", round(df["cost_usd"].sum(), 2))

    print("\nService distribution:")
    print(df["service"].value_counts())

    print("\nFirst five records:")
    print(df.head())


if __name__ == "__main__":
    main()
