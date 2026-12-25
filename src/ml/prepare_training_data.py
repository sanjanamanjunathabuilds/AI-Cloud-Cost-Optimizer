
from pathlib import Path

import pandas as pd


def prepare_training_data():
    # Load forecasting dataset
    input_file = Path("data/processed/forecasting_data.csv")
    df = pd.read_csv(input_file)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Date-based features
    df["day_of_week"] = df["date"].dt.day_of_week
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day_of_year"] = df["date"].dt.day_of_year

    # Trend feature
    df["trend_index"] = range(len(df))

    # Previous cost features
    df["lag_1"] = df["total_cost"].shift(1)
    df["lag_7"] = df["total_cost"].shift(7)
    df["lag_14"] = df["total_cost"].shift(14)

    # Average of the previous seven days
    df["rolling_mean_7"] = (
        df["total_cost"]
        .shift(1)
        .rolling(window=7)
        .mean()
    )

    # Remove rows without enough historical data
    df = df.dropna().reset_index(drop=True)

    # Define model features and target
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

    X = df[feature_columns]
    y = df["total_cost"]

    # Chronological 80:20 split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # Save training and testing datasets
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_data = X_train.copy()
    train_data["total_cost"] = y_train
    train_data["date"] = df["date"].iloc[:split_index].values

    test_data = X_test.copy()
    test_data["total_cost"] = y_test
    test_data["date"] = df["date"].iloc[split_index:].values

    train_data.to_csv(output_dir / "train_data.csv", index=False)
    test_data.to_csv(output_dir / "test_data.csv", index=False)

    print("=" * 50)
    print("TRAINING DATA PREPARED SUCCESSFULLY")
    print("=" * 50)

    print("Original records:", len(pd.read_csv(input_file)))
    print("Records after feature engineering:", len(df))

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining date range:")
    print(df["date"].iloc[0], "to",
          df["date"].iloc[split_index - 1])

    print("\nTesting date range:")
    print(df["date"].iloc[split_index], "to",
          df["date"].iloc[-1])

    print("\nFeatures:")
    print(feature_columns)

    print("\nMissing values:", df[feature_columns].isnull().sum().sum())

    print("\nTraining data saved to data/processed/train_data.csv")
    print("Testing data saved to data/processed/test_data.csv")


if __name__ == "__main__":
    prepare_training_data()
