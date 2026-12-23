# AI-Based Cloud Cost Optimization System

An intelligent cloud cost analysis and forecasting system using Python, Machine Learning, and cloud computing technologies. The project aims to help identify cloud spending patterns, forecast future costs, detect anomalies, and recommend resource optimization opportunities.

## Key Features

- Synthetic cloud billing dataset generation
- Exploratory Data Analysis (EDA)
- Cloud cost analysis by service and region
- Feature engineering for time-series forecasting
- Daily cloud cost forecasting using Machine Learning
- Linear Regression and Random Forest models
- Model evaluation using MAE, RMSE, and MAPE
- Actual vs. predicted cost visualization
- Model performance comparison

## Technology Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Development:** Git, GitHub, VS Code
- **Planned Integration:** Streamlit, FastAPI, Google Gemini, AWS, Docker

## Dataset

The current project uses synthetically generated cloud billing data for development and experimentation.

The forecasting dataset contains:
- 730 days of simulated daily cloud costs.
- Trend, weekly seasonality, annual seasonality, and random variations.
- Time-based and lag-based forecasting features.

**Note:** The current results are based on simulated data and should not be interpreted as results from real AWS billing accounts.

## Machine Learning Models

Two regression models have been implemented:

1. Linear Regression
2. Random Forest Regressor

The dataset is divided chronologically into training and testing sets to preserve the time-series order.

### Model Evaluation Results

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 8.52 | 8.88 |
| RMSE | 11.28 | 11.72 |
| MAPE | 4.00% | 4.13% |

Linear Regression achieved slightly lower error across all three evaluation metrics on the current test dataset.

## Visualizations

### Actual vs. Predicted Daily Cloud Costs

![Actual vs Predicted](screenshots/actual_vs_predicted.png)

### Machine Learning Model Comparison

![Model Comparison](screenshots/model_comparison.png)
## Anomaly Detection

An Isolation Forest model is used to identify unusual patterns in the synthetic cloud billing dataset.

**Implementation:**
- Algorithm: Isolation Forest
- Number of estimators: 200
- Contamination parameter: 0.05 (5%)
- Features: Usage quantity, unit rate, cost, and month
- Feature scaling: StandardScaler

**Detection Results:**

| Category | Records |
|---|---:|
| Total billing records | 3,000 |
| Normal records | 2,850 |
| Model-flagged anomalies | 150 |

The model assigns an anomaly score and label to each billing record. These are model-flagged unusual patterns, not confirmed billing errors.

**Visualizations**

![Anomaly Detection](screenshots/anomaly_detection.png)

![Anomalies by Service](screenshots/anomaly_distribution.png)

## Project Structure

```text
AI-Cloud-Cost-Optimizer/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── screenshots/
├── src/
│   ├── data/
│   │   ├── generate_dataset.py
│   │   ├── validate_dataset.py
│   │   └── generate_forecasting_data.py
│   ├── analysis/
│   │   ├── eda.py
│   │   ├── feature_engineering.py
│   │   ├── advanced_eda.py
│   │   ├── cost_analysis.py
│   │   ├── plot_forecasting_results.py
│   │   └── visualize_anomalies.py
│   └── ml/
│       ├── prepare_training_data.py
│       ├── train_linear_regression.py
│       ├── train_random_forest.py
│       ├── evaluate_models.py
│       └── detect_anomalies.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Reproducing the Project

Install the project dependencies in your Python environment, then run these commands from the project root:

```bash
python -m src.data.generate_forecasting_data
python -m src.ml.prepare_training_data
python -m src.ml.train_linear_regression
python -m src.ml.train_random_forest
python -m src.ml.evaluate_models
python -m src.analysis.plot_forecasting_results
python -m src.ml.detect_anomalies
python -m src.analysis.visualize_anomalies
```

The scripts generate processed datasets, trained models, evaluation results, predictions, and visualization images.

## Project Progress

- **Day 1:** Development environment and project structure setup.
- **Day 2:** Synthetic cloud billing dataset generation and validation.
- **Day 3:** Exploratory data analysis and feature engineering.
- **Day 4:** Cost forecasting using Linear Regression and Random Forest, model evaluation, and visualization.
- **Day 5:** Anomaly detection using Isolation Forest, anomaly analysis, and visualization.
## Future Work
1. Improve forecasting models and evaluate additional algorithms.
2. Develop intelligent cloud resource optimization recommendations.
3. Build an interactive Streamlit dashboard.
4. Develop a FastAPI backend.
5. Integrate Google Gemini AI for intelligent insights.
6. Integrate real AWS billing data.
7. Containerize and explore deployment using Docker and AWS.

## Disclaimer

This is an academic and experimental project. Current billing and forecasting results use simulated data. Real-world cloud cost optimization will require integration and validation with actual cloud billing information.
