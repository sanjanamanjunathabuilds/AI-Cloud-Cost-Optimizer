
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BILLING_FILE = DATA / "raw" / "aws_billing_data.csv"
PREDICTION_FILE = DATA / "processed" / "model_predictions.csv"
ANOMALY_FILE = DATA / "processed" / "anomaly_detection_results.csv"
RECOMMENDATION_FILE = DATA / "processed" / "optimization_recommendations.csv"

# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="CloudPilot AI API",
    description="REST API for AI-Based Cloud Cost Optimization",
    version="1.0.0",
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_csv(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Required data file not found: {file_path.name}",
        )

    return pd.read_csv(file_path)


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to CloudPilot AI API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "CloudPilot AI",
    }


# --------------------------------------------------
# SUMMARY ENDPOINT
# --------------------------------------------------

@app.get("/summary")
def get_summary():
    billing = load_csv(BILLING_FILE)

    return {
        "total_spending_usd": round(
            float(billing["cost_usd"].sum()), 2
        ),
        "total_transactions": len(billing),
        "average_transaction_cost": round(
            float(billing["cost_usd"].mean()), 2
        ),
        "total_services": int(billing["service"].nunique()),
    }


# --------------------------------------------------
# SERVICE SPENDING ENDPOINT
# --------------------------------------------------

@app.get("/services")
def get_services():
    billing = load_csv(BILLING_FILE)

    result = (
        billing.groupby("service")["cost_usd"]
        .sum()
        .reset_index()
        .sort_values("cost_usd", ascending=False)
    )

    return result.to_dict(orient="records")


# --------------------------------------------------
# FORECAST ENDPOINT
# --------------------------------------------------

@app.get("/forecast")
def get_forecast():
    predictions = load_csv(PREDICTION_FILE)

    return predictions.to_dict(orient="records")


# --------------------------------------------------
# ANOMALY ENDPOINT
# --------------------------------------------------

@app.get("/anomalies")
def get_anomalies():
    anomalies = load_csv(ANOMALY_FILE)

    if "anomaly_status" in anomalies.columns:
        result = anomalies[
            anomalies["anomaly_status"].astype(str).str.lower()
            .str.contains("anomaly", na=False)
        ]

    elif "anomaly_label" in anomalies.columns:
        result = anomalies[anomalies["anomaly_label"] == -1]

    else:
        result = anomalies.iloc[0:0]

    return {
        "total_flagged_records": len(result),
        "records": result.to_dict(orient="records"),
    }


# --------------------------------------------------
# RECOMMENDATIONS ENDPOINT
# --------------------------------------------------

@app.get("/recommendations")
def get_recommendations():
    recommendations = load_csv(RECOMMENDATION_FILE)

    return {
        "total_recommendations": len(recommendations),
        "estimated_savings_usd": round(
            float(recommendations["estimated_savings_usd"].sum()), 2
        ),
        "recommendations": recommendations.to_dict(orient="records"),
    }
