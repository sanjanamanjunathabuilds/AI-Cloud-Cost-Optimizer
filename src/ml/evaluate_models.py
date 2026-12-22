
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)


def evaluate_models():

    # Load test data
    test_df = pd.read_csv("data/processed/test_data.csv")

    # Separate features and actual values
    y_test = test_df["total_cost"]

    model_files = {
        "Linear Regression": "models/linear_regression.pkl",
        "Random Forest": "models/random_forest.pkl",
    }

    results = []
    predictions = pd.DataFrame({
        "date": test_df["date"],
        "actual_cost": y_test,
    })

    for model_name, model_path in model_files.items():

        # Load saved model
        saved_model = joblib.load(model_path)

        model = saved_model["model"]
        feature_columns = saved_model["features"]

        X_test = test_df[feature_columns]

        # Generate predictions
        y_pred = model.predict(X_test)

        # Evaluation metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        # MAPE: exclude zero actual values
        nonzero_mask = y_test != 0

        mape = (
            np.mean(
                np.abs(
                    (y_test[nonzero_mask] - y_pred[nonzero_mask])
                    / y_test[nonzero_mask]
                )
            ) * 100
        )

        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
        })

        predictions[
            model_name.lower().replace(" ", "_") + "_prediction"
        ] = y_pred

        print("\n" + "=" * 45)
        print(model_name)
        print("=" * 45)
        print(f"MAE:  ${mae:.4f}")
        print(f"RMSE: ${rmse:.4f}")
        print(f"MAPE: {mape:.2f}%")

    # Save comparison results
    results_df = pd.DataFrame(results)

    output_dir = Path("data/processed")
    results_df.to_csv(
        output_dir / "model_evaluation.csv",
        index=False
    )

    predictions.to_csv(
        output_dir / "model_predictions.csv",
        index=False
    )

    print("\n" + "=" * 45)
    print("MODEL COMPARISON")
    print("=" * 45)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    print("data/processed/model_evaluation.csv")
    print("data/processed/model_predictions.csv")


if __name__ == "__main__":
    evaluate_models()
