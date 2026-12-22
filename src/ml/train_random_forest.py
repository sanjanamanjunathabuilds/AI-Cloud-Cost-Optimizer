
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor


def train_random_forest():

    # Load training data
    train_df = pd.read_csv("data/processed/train_data.csv")

    # Define features
    feature_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "quarter",
        "day_of_year",
        "trend_index",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_mean_7",
    ]

    X_train = train_df[feature_columns]
    y_train = train_df["total_cost"]

    # Create Random Forest model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )

    # Train model
    model.fit(X_train, y_train)

    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    model_file = models_dir / "random_forest.pkl"

    joblib.dump(
        {
            "model": model,
            "features": feature_columns,
        },
        model_file
    )

    print("=" * 50)
    print("RANDOM FOREST TRAINED SUCCESSFULLY")
    print("=" * 50)

    print("Training records:", len(X_train))
    print("Number of features:", len(feature_columns))
    print("Number of trees:", model.n_estimators)

    print("\nFeature importance:")

    for name, importance in sorted(
        zip(feature_columns, model.feature_importances_),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{name}: {importance:.4f}")

    print("\nModel saved to:", model_file)


if __name__ == "__main__":
    train_random_forest()
