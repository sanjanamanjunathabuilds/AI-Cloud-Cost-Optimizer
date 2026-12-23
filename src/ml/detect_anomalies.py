
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_anomalies():

    # Load billing dataset
    input_file = "data/raw/aws_billing_data.csv"
    df = pd.read_csv(input_file)

    # Select numerical features
    feature_columns = [
        "usage_quantity",
        "unit_rate",
        "cost_usd",
        "month"
    ]

    X = df[feature_columns]

    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Initialize Isolation Forest
    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42
    )

    # Train model and predict anomalies
    predictions = model.fit_predict(X_scaled)

    # Add anomaly results
    df["anomaly_score"] = model.decision_function(X_scaled)
    df["anomaly_label"] = predictions
    df["anomaly_status"] = df["anomaly_label"].map({
        1: "Normal",
        -1: "Anomaly"
    })

    # Save trained model and scaler
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": feature_columns
        },
        model_dir / "isolation_forest.pkl"
    )

    # Save detection results
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "anomaly_detection_results.csv"
    df.to_csv(output_file, index=False)

    # Display summary
    anomaly_count = (predictions == -1).sum()
    normal_count = (predictions == 1).sum()

    print("\nANOMALY DETECTION COMPLETED")
    print("--------------------------------")
    print("Total billing records:", len(df))
    print("Normal records:", normal_count)
    print("Anomalies detected:", anomaly_count)
    print("Anomaly percentage:",
          round(anomaly_count / len(df) * 100, 2), "%")
    print("Results saved to:", output_file)
    print("Model saved to: models/isolation_forest.pkl")


if __name__ == "__main__":
    detect_anomalies()
