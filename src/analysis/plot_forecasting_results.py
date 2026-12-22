
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecasting_results():

    # Load predictions and evaluation results
    predictions = pd.read_csv(
        "data/processed/model_predictions.csv"
    )

    evaluation = pd.read_csv(
        "data/processed/model_evaluation.csv"
    )

    predictions["date"] = pd.to_datetime(
        predictions["date"]
    )

    output_dir = Path("screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    # GRAPH 1: Actual vs Predicted Costs
    plt.figure(figsize=(14, 6))

    plt.plot(
        predictions["date"],
        predictions["actual_cost"],
        label="Actual Cost",
        linewidth=2
    )

    plt.plot(
        predictions["date"],
        predictions["linear_regression_prediction"],
        label="Linear Regression",
        linestyle="--"
    )

    plt.plot(
        predictions["date"],
        predictions["random_forest_prediction"],
        label="Random Forest",
        linestyle=":"
    )

    plt.title("Actual vs Predicted Daily Cloud Costs")
    plt.xlabel("Date")
    plt.ylabel("Daily Cloud Cost (USD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        output_dir / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # GRAPH 2: Model Comparison
    metrics = ["MAE", "RMSE", "MAPE"]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, metric in zip(axes, metrics):

        ax.bar(
            evaluation["Model"],
            evaluation[metric]
        )

        ax.set_title(f"{metric} Comparison")
        ax.set_ylabel(
            "Percentage (%)" if metric == "MAPE"
            else "Error (USD)"
        )

        ax.tick_params(
            axis="x",
            rotation=15
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

    fig.suptitle("Machine Learning Model Performance")
    plt.tight_layout()

    plt.savefig(
        output_dir / "model_comparison.png",
        dpi=300
    )

    plt.close()

    print("FORECASTING VISUALIZATIONS CREATED")
    print("1. screenshots/actual_vs_predicted.png")
    print("2. screenshots/model_comparison.png")


if __name__ == "__main__":
    plot_forecasting_results()
