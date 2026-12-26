
from pathlib import Path
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BILLING_FILE = DATA / "raw" / "aws_billing_data.csv"
ANOMALY_FILE = DATA / "processed" / "anomaly_detection_results.csv"
PREDICTION_FILE = DATA / "processed" / "model_predictions.csv"
EVALUATION_FILE = DATA / "processed" / "model_evaluation.csv"
RECOMMENDATION_FILE = DATA / "processed" / "optimization_recommendations.csv"
# --------------------------------------------------
# FASTAPI CONNECTION
# --------------------------------------------------

API_BASE_URL = "http://127.0.0.1:8000"


@st.cache_data(ttl=30)
def get_api_data(endpoint):
    try:
        response = requests.get(
            f"{API_BASE_URL}/{endpoint}",
            timeout=3,
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CloudPilot AI | Cloud Cost Intelligence",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    .stApp {
        background: #0b1020;
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: #11182b;
        border-right: 1px solid #27324b;
    }

    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }

    .hero {
        padding: 34px;
        border-radius: 20px;
        background: linear-gradient(120deg, #312e81, #4338ca, #2563eb);
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero p {
        color: #dbeafe;
        font-size: 16px;
        margin-bottom: 0;
    }

    .section-title {
        font-size: 23px;
        font-weight: 700;
        margin-top: 18px;
        margin-bottom: 14px;
        color: #f8fafc;
    }

    .small-note {
        color: #94a3b8;
        font-size: 12px;
    }

    div[data-testid="stMetric"] {
        background: #151f35;
        border: 1px solid #293753;
        padding: 18px;
        border-radius: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
    }

    .stTabs [data-baseweb="tab"] {
        color: #cbd5e1;
    }

    .stButton button,
    .stDownloadButton button {
        border-radius: 9px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    billing = pd.read_csv(BILLING_FILE)
    anomalies = pd.read_csv(ANOMALY_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)
    evaluation = pd.read_csv(EVALUATION_FILE)
    recommendations = pd.read_csv(RECOMMENDATION_FILE)

    billing["billing_date"] = pd.to_datetime(
        billing["billing_date"], errors="coerce"
    )

    anomalies["billing_date"] = pd.to_datetime(
        anomalies["billing_date"], errors="coerce"
    )

    predictions["date"] = pd.to_datetime(
        predictions["date"], errors="coerce"
    )

    return billing, anomalies, predictions, evaluation, recommendations


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

try:
    (
        billing,
        anomalies,
        predictions,
        evaluation,
        recommendations,
    ) = load_data()

except FileNotFoundError as error:
    st.error(f"Required project data file was not found: {error}")
    st.info(
        "Please check that the data/raw and data/processed "
        "directories contain the required CSV files."
    )
    st.stop()

if billing.empty:
    st.error("The billing dataset is empty.")
    st.stop()


# --------------------------------------------------
# COMMON CALCULATIONS
# --------------------------------------------------

total_spending = billing["cost_usd"].sum()
total_transactions = len(billing)
average_cost = billing["cost_usd"].mean()

service_spending = (
    billing.groupby("service")["cost_usd"]
    .sum()
    .sort_values(ascending=False)
)

monthly_spending = (
    billing.groupby("month")["cost_usd"]
    .sum()
    .reset_index()
)

# Use billing dates for a chronological monthly chart.
billing["billing_month"] = (
    billing["billing_date"].dt.to_period("M").astype(str)
)

monthly_trend = (
    billing.groupby("billing_month")["cost_usd"]
    .sum()
    .reset_index()
    .sort_values("billing_month")
)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# ☁️ CloudPilot AI")

    st.caption("CLOUD COST INTELLIGENCE")

    st.divider()

    page_options = {
        "🏠  Overview": "Overview",
        "📊  Cost Analytics": "Cost Analytics",
        "🔮  AI Forecasting": "AI Forecasting",
        "🚨  Anomaly Detection": "Anomaly Detection",
        "💡  Smart Recommendations": "Smart Recommendations",
        "🗂️  Data Explorer": "Data Explorer",
    }

    selected_page = st.radio(
        "NAVIGATION",
        list(page_options.keys()),
    )

    page = page_options[selected_page]

    st.divider()

    st.markdown("### ⚙️ Project information")
    st.caption("AI-Based Cloud Cost Optimization")
    st.caption("Python • Machine Learning • Streamlit")

    st.divider()

    api_health = get_api_data("health")

    if api_health and api_health.get("status") == "healthy":
        st.success("FastAPI: Connected")

        api_summary = get_api_data("summary")

        if api_summary:
            st.metric(
                "API Cloud Spending",
                f"${api_summary['total_spending_usd']:,.2f}",
            )

    else:
        st.warning("FastAPI: Offline")


    st.markdown(
        '<p class="small-note">'
        'Data source: Synthetic billing dataset'
        '</p>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# REUSABLE PAGE HEADER
# --------------------------------------------------

def page_header(title, description):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    page_header(
        "Cloud Cost Intelligence",
        "Understand your cloud spending, discover patterns, "
        "and explore optimization opportunities.",
    )

    st.markdown(
        '<div class="section-title">Your spending at a glance</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Cloud Spending",
        f"${total_spending:,.2f}",
    )

    col2.metric(
        "Total Transactions",
        f"{total_transactions:,}",
    )

    col3.metric(
        "Average Transaction",
        f"${average_cost:,.2f}",
    )

    col4.metric(
        "Cloud Services",
        f"{billing['service'].nunique()}",
    )

    st.markdown(
        '<div class="section-title">Spending insights</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            service_spending.reset_index(),
            names="service",
            values="cost_usd",
            hole=0.55,
            title="Spending by Cloud Service",
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        fig = px.bar(
            monthly_trend,
            x="billing_month",
            y="cost_usd",
            title="Monthly Cloud Spending",
            labels={
                "billing_month": "Month",
                "cost_usd": "Cost (USD)",
            },
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-45,
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown(
        '<div class="section-title">Key insights</div>',
        unsafe_allow_html=True,
    )

    highest_service = service_spending.idxmax()

    st.info(
        f"{highest_service} is currently the highest-spending "
        f"service in this dataset."
    )

    st.success(
        f"The dataset contains {total_transactions:,} billing "
        "records across multiple cloud services."
    )

    st.caption(
        "All displayed spending figures are calculated from "
        "the project's synthetic billing dataset."
    )


# --------------------------------------------------
# COST ANALYTICS PAGE
# --------------------------------------------------

elif page == "Cost Analytics":

    page_header(
        "Cost Analytics",
        "Explore cloud expenses by billing period, service, and region.",
    )

    st.caption(
        "Filter your cloud spending by date and service "
        "to understand where your budget is going."
    )

    date_col, service_col = st.columns(2)

    with date_col:

        min_date = billing["billing_date"].min().date()
        max_date = billing["billing_date"].max().date()

        date_range = st.date_input(
            "Select billing period",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    with service_col:

        services = sorted(billing["service"].dropna().unique())

        selected_services = st.multiselect(
            "Select cloud services",
            services,
            default=services,
        )

    if not selected_services:
        st.warning("Please select at least one cloud service.")
        st.stop()

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.warning("Please select both a start date and an end date.")
        st.stop()

    start_date, end_date = date_range

    filtered = billing[
        (billing["service"].isin(selected_services))
        & (billing["billing_date"].dt.date >= start_date)
        & (billing["billing_date"].dt.date <= end_date)
    ]

    if filtered.empty:
        st.warning("No billing records found for these filters.")
        st.stop()

    a, b, c = st.columns(3)

    a.metric(
        "Filtered Spending",
        f"${filtered['cost_usd'].sum():,.2f}",
    )

    b.metric(
        "Transactions",
        f"{len(filtered):,}",
    )

    c.metric(
        "Average Cost",
        f"${filtered['cost_usd'].mean():,.2f}",
    )

    left, right = st.columns(2)

    with left:

        service_data = (
            filtered.groupby("service")["cost_usd"]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            service_data,
            x="service",
            y="cost_usd",
            color="service",
            title="Spending by Service",
            labels={"cost_usd": "Cost (USD)"},
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        region_data = (
            filtered.groupby("region")["cost_usd"]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            region_data,
            names="region",
            values="cost_usd",
            hole=0.45,
            title="Spending by Region",
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, width="stretch")

    daily_data = (
        filtered.groupby("billing_date")["cost_usd"]
        .sum()
        .reset_index()
        .sort_values("billing_date")
    )

    fig = px.line(
        daily_data,
        x="billing_date",
        y="cost_usd",
        title="Daily Spending Trend",
        markers=True,
        labels={
            "billing_date": "Billing Date",
            "cost_usd": "Cost (USD)",
        },
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# AI FORECASTING PAGE
# --------------------------------------------------

elif page == "AI Forecasting":

    page_header(
        "AI Cost Forecasting",
        "Explore machine learning predictions and compare forecasting models.",
    )

    if predictions.empty or evaluation.empty:
        st.warning("Forecasting results are not available.")
        st.stop()

    best_model = evaluation.sort_values("MAE").iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model",
        str(best_model["Model"]),
    )

    col2.metric(
        "MAE",
        f"{best_model['MAE']:.2f}",
    )

    col3.metric(
        "RMSE",
        f"{best_model['RMSE']:.2f}",
    )

    st.markdown(
        '<div class="section-title">Actual vs Predicted Cost</div>',
        unsafe_allow_html=True,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=predictions["date"],
            y=predictions["actual_cost"],
            mode="lines",
            name="Actual Cost",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=predictions["date"],
            y=predictions["linear_regression_prediction"],
            mode="lines",
            name="Linear Regression",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=predictions["date"],
            y=predictions["random_forest_prediction"],
            mode="lines",
            name="Random Forest",
        )
    )

    fig.update_layout(
        title="Forecasting Model Comparison",
        xaxis_title="Date",
        yaxis_title="Cost (USD)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        evaluation,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Predictions and evaluation metrics are based on the "
        "project's saved model results and test dataset."
    )


# --------------------------------------------------
# ANOMALY DETECTION PAGE
# --------------------------------------------------

elif page == "Anomaly Detection":

    page_header(
        "Anomaly Detection",
        "Identify unusual billing observations using machine learning.",
    )

    if anomalies.empty:
        st.warning("Anomaly detection results are not available.")
        st.stop()

    if "anomaly_status" in anomalies.columns:

        anomaly_data = anomalies[
            anomalies["anomaly_status"].astype(str).str.lower()
            .str.contains("anomaly", na=False)
        ]

    elif "anomaly_label" in anomalies.columns:

        anomaly_data = anomalies[
            anomalies["anomaly_label"] == -1
        ]

    else:
        anomaly_data = anomalies.iloc[0:0]

    anomaly_count = len(anomaly_data)
    normal_count = len(anomalies) - anomaly_count

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(anomalies):,}",
    )

    col2.metric(
        "Normal Records",
        f"{normal_count:,}",
    )

    col3.metric(
        "Flagged Records",
        f"{anomaly_count:,}",
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            names=["Normal", "Flagged"],
            values=[normal_count, anomaly_count],
            hole=0.5,
            title="Anomaly Distribution",
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        if not anomaly_data.empty:

            service_anomalies = (
                anomaly_data.groupby("service")
                .size()
                .reset_index(name="count")
            )

            fig = px.bar(
                service_anomalies,
                x="service",
                y="count",
                color="service",
                title="Flagged Records by Service",
            )

            fig.update_layout(
                template="plotly_dark",
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig, width="stretch")

        else:
            st.info("No flagged records are available.")

    st.markdown(
        '<div class="section-title">Flagged Billing Records</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        anomaly_data,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Flagged records are unusual observations identified by "
        "the Isolation Forest model. They are not confirmed billing errors."
    )


# --------------------------------------------------
# SMART RECOMMENDATIONS PAGE
# --------------------------------------------------

elif page == "Smart Recommendations":

    page_header(
        "Smart Recommendations",
        "Explore opportunities to improve cloud resource efficiency.",
    )

    if recommendations.empty:
        st.warning("Optimization recommendations are not available.")
        st.stop()

    total_recommendations = len(recommendations)

    potential_savings = recommendations[
        "estimated_savings_usd"
    ].sum()

    recommendation_types = (
        recommendations["recommendation_type"]
        .value_counts()
        .reset_index()
    )

    recommendation_types.columns = [
        "Recommendation Type",
        "Count",
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Recommendations",
        f"{total_recommendations}",
    )

    col2.metric(
        "Estimated Savings",
        f"${potential_savings:,.2f}",
    )

    col3.metric(
        "Services Covered",
        f"{recommendations['service'].nunique()}",
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            recommendation_types,
            x="Recommendation Type",
            y="Count",
            color="Recommendation Type",
            title="Recommendations by Category",
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        savings_by_service = (
            recommendations.groupby("service")["estimated_savings_usd"]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            savings_by_service,
            names="service",
            values="estimated_savings_usd",
            hole=0.45,
            title="Estimated Savings by Service",
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown(
        '<div class="section-title">Recommendation Details</div>',
        unsafe_allow_html=True,
    )

    selected_type = st.selectbox(
        "Filter recommendation category",
        ["All"] + sorted(
            recommendations["recommendation_type"]
            .dropna()
            .unique()
            .tolist()
        ),
    )

    if selected_type == "All":
        recommendation_view = recommendations
    else:
        recommendation_view = recommendations[
            recommendations["recommendation_type"] == selected_type
        ]

    st.dataframe(
        recommendation_view,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Savings figures are illustrative estimates generated by "
        "the project's rule-based recommendation logic. "
        "They are not guaranteed or verified savings."
    )


# --------------------------------------------------
# DATA EXPLORER PAGE
# --------------------------------------------------

elif page == "Data Explorer":

    page_header(
        "Data Explorer",
        "Inspect the billing records used throughout the project.",
    )

    st.markdown(
        '<div class="section-title">Explore billing data</div>',
        unsafe_allow_html=True,
    )

    available_services = sorted(
        billing["service"].dropna().unique()
    )

    selected_service = st.selectbox(
        "Choose a cloud service",
        ["All Services"] + available_services,
    )

    if selected_service == "All Services":
        explorer_data = billing
    else:
        explorer_data = billing[
            billing["service"] == selected_service
        ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Displayed Records",
        f"{len(explorer_data):,}",
    )

    col2.metric(
        "Displayed Spending",
        f"${explorer_data['cost_usd'].sum():,.2f}",
    )

    st.dataframe(
        explorer_data,
        width="stretch",
        hide_index=True,
    )

    csv_data = explorer_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Billing Data as CSV",
        data=csv_data,
        file_name="cloud_billing_data.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <p style="color:#94a3b8; font-size:13px;">
            ☁️ CloudPilot AI · AI-Based Cloud Cost Optimization System
        </p>
        <p style="color:#64748b; font-size:11px;">
            Built with Python, Machine Learning, Pandas,
            Plotly and Streamlit
        </p>
        <p style="color:#64748b; font-size:11px;">
            Demonstration project using synthetic billing data.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
