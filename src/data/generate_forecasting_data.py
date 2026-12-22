
from pathlib import Path

import numpy as np
import pandas as pd


def generate_forecasting_data(number_of_days=730, seed=42):
    """Generate simulated daily cloud costs for forecasting."""

    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        start="2025-01-01",
        periods=number_of_days,
        freq="D"
    )

    day_number = np.arange(number_of_days)

    # Gradual increase in cloud spending
    trend = 150 + (0.12 * day_number)

    # Weekly spending pattern
    weekly_pattern = 12 * np.sin(
        2 * np.pi * day_number / 7
    )

    # Seasonal spending pattern
    seasonal_pattern = 20 * np.sin(
        2 * np.pi * day_number / 365.25
    )

    # Random daily fluctuations
    noise = rng.normal(0, 8, number_of_days)

    # Occasional simulated cost spikes
    spikes = np.zeros(number_of_days)
    spike_days = rng.choice(
        number_of_days,
        size=12,
        replace=False
    )
    spikes[spike_days] = rng.uniform(20, 60, size=12)

    total_cost = (
        trend
        + weekly_pattern
        + seasonal_pattern
        + noise
        + spikes
    )

    total_cost = np.maximum(total_cost, 1)

    df = pd.DataFrame({
        "date": dates,
        "total_cost": np.round(total_cost, 2)
    })

    return df


def main():
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_forecasting_data()

    output_file = output_dir / "forecasting_data.csv"
    df.to_csv(output_file, index=False)

    print("=" * 50)
    print("FORECASTING DATA GENERATED SUCCESSFULLY")
    print("=" * 50)

    print("Total records:", len(df))
    print("Start date:", df["date"].min().date())
    print("End date:", df["date"].max().date())
    print("Average daily cost: $", round(df["total_cost"].mean(), 2))
    print("Minimum daily cost: $", round(df["total_cost"].min(), 2))
    print("Maximum daily cost: $", round(df["total_cost"].max(), 2))

    print("\nFirst five records:")
    print(df.head())

    print("\nLast five records:")
    print(df.tail())

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()
