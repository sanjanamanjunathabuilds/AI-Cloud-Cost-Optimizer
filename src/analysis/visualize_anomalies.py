
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def visualize_anomalies():

    # Load anomaly detection results
    df = pd.read_csv(
        "data/processed/anomaly_detection_results.csv"
    )

    output_dir = Path("screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    normal = df[df["anomaly_status"] == "Normal"]
    anomalies = df[df["anomaly_status"] == "Anomaly"]

    # GRAPH 1: Normal vs Anomalous Billing Records
    plt.figure(figsize=(12, 6))

    plt.scatter(
        normal["usage_quantity"],
        normal["cost_usd"],
        label="Normal",
        alpha=0.5,
        s=20
    )

    plt.scatter(
        anomalies["usage_quantity"],
        anomalies["cost_usd"],
        label="Anomaly",
        alpha=0.8,
        s=35,
        marker="x"
    )

    plt.title("Cloud Billing Anomaly Detection")
    plt.xlabel("Usage Quantity")
    plt.ylabel("Cost (USD)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "anomaly_detection.png",
        dpi=300
    )

    plt.close()

    # GRAPH 2: Anomalies by Cloud Service
    service_counts = anomalies["service"].value_counts()

    plt.figure(figsize=(9, 6))

    plt.bar(
        service_counts.index,
        service_counts.values
    )

    plt.title("Anomalies by Cloud Service")
    plt.xlabel("Cloud Service")
    plt.ylabel("Number of Anomalies")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "anomaly_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nANOMALY VISUALIZATIONS CREATED")
    print("1. screenshots/anomaly_detection.png")
    print("2. screenshots/anomaly_distribution.png")


if __name__ == "__main__":
    visualize_anomalies()
