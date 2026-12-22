
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression


def train_linear_regression():

    # Load training dataset
    train_file = Path("data/processed/train_data.csv")
    train_df = pd.read_csv(train_file)

    # Define input features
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

    # Separate input features and target
    X_train = train_df[feature_columns]
    y_train = train_df["total_cost"]

    # Create Linear Regression model
    model = LinearRegression()

    # Train the model
    model.fit(X_train, y_train)

    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save trained model and feature information
    model_file = models_dir / "linear_regression.pkl"

    joblib.dump(
        {
            "model": model,
            "features": feature_columns,
        },
        model_file
    )

    # Display training results
    print("=" * 50)
    print("LINEAR REGRESSION TRAINED SUCCESSFULLY")
    print("=" * 50)

    print("Training records:", len(X_train))
    print("Number of features:", len(feature_columns))

    print("\nFeatures used:")
    for feature in feature_columns:
        print("-", feature)

    print("\nModel coefficients:")
    for name, coefficient in zip(
        feature_columns, model.coef_
    ):
        print(f"{name}: {coefficient:.4f}")

    print("\nIntercept:", round(model.intercept_, 4))

    print("\nModel saved to:", model_file)


if __name__ == "__main__":
    train_linear_regression()
