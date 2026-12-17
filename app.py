
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation & BI",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation & Business Intelligence")

st.markdown(
    "An interactive customer analytics dashboard "
    "powered by RFM analysis and K-Means clustering."
)


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "online_retail_II.xlsx"
MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
PCA_PATH = BASE_DIR / "models" / "pca_model.pkl"


# --------------------------------------------------
# CHECK REQUIRED FILES
# --------------------------------------------------

required_files = {
    "Dataset": DATA_PATH,
    "K-Means model": MODEL_PATH,
    "Scaler": SCALER_PATH,
    "PCA model": PCA_PATH
}

missing_files = [
    f"{name}: {path}"
    for name, path in required_files.items()
    if not path.is_file()
]

if missing_files:
    st.error("The following required files are missing:")

    for file in missing_files:
        st.write(f"❌ {file}")

    st.stop()


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)

    return model, scaler, pca


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    df = pd.read_excel(DATA_PATH, sheet_name=0)

    required_columns = [
        "Invoice",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    # Convert transaction date
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

    # Remove invalid dates
    df = df.dropna(subset=["InvoiceDate"])

    # Remove duplicates
    df = df.drop_duplicates()

    # Remove missing customer IDs
    df = df.dropna(subset=["Customer ID"])

    # Remove cancelled invoices
    df = df[
        ~df["Invoice"].astype(str).str.strip().str.startswith("C")
    ]

    # Remove invalid quantities and prices
    df = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    if df.empty:
        raise ValueError(
            "No valid transactions remain after cleaning."
        )

    # Convert customer ID to integer
    df["Customer ID"] = df["Customer ID"].astype(int)

    # Calculate transaction revenue
    df["TotalPrice"] = df["Quantity"] * df["Price"]

    return df


# --------------------------------------------------
# CUSTOMER RFM AND CLUSTERING
# --------------------------------------------------

@st.cache_data
def create_customer_segments(df):

    snapshot_date = (
        df["InvoiceDate"].max() + pd.Timedelta(days=1)
    )

    # Calculate RFM metrics
    rfm = df.groupby("Customer ID").agg(
        Recency=(
            "InvoiceDate",
            lambda x: (snapshot_date - x.max()).days
        ),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalPrice", "sum")
    )

    # Maintain the same feature order used during training
    feature_columns = [
        "Recency",
        "Frequency",
        "Monetary"
    ]

    # Log transformation
    rfm_log = np.log1p(rfm[feature_columns])

    # Load fitted models
    model, scaler, pca = load_models()

    # Scale features
    scaled_features = scaler.transform(rfm_log)

    # Predict customer clusters
    rfm["Cluster"] = model.predict(scaled_features)

    # PCA coordinates
    pca_features = pca.transform(scaled_features)

    rfm["PC1"] = pca_features[:, 0]
    rfm["PC2"] = pca_features[:, 1]

    # Identify each customer's most common country
    customer_country = (
        df.groupby("Customer ID")["Country"]
        .agg(lambda x: x.mode().iloc[0])
        .rename("Country")
    )

    rfm = rfm.join(customer_country)

    return rfm


# --------------------------------------------------
# LOAD APPLICATION DATA
# --------------------------------------------------

try:

    df = load_data()

    rfm = create_customer_segments(df)

except Exception as error:

    st.error("Unable to load the dashboard data.")

    st.exception(error)

    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

countries = (
    ["All Countries"] +
    sorted(rfm["Country"].dropna().unique().tolist())
)

selected_country = st.sidebar.selectbox(
    "Select Country",
    countries
)

clusters = (
    ["All Clusters"] +
    sorted(rfm["Cluster"].unique().tolist())
)

selected_cluster = st.sidebar.selectbox(
    "Select Customer Segment",
    clusters
)


# --------------------------------------------------
# FILTER CUSTOMER RECORDS
# --------------------------------------------------

filtered_rfm = rfm.copy()

if selected_country != "All Countries":

    filtered_rfm = filtered_rfm[
        filtered_rfm["Country"] == selected_country
    ]

if selected_cluster != "All Clusters":

    filtered_rfm = filtered_rfm[
        filtered_rfm["Cluster"] == selected_cluster
    ]


# --------------------------------------------------
# FILTER TRANSACTION RECORDS
# --------------------------------------------------

filtered_df = df.copy()

if selected_country != "All Countries":

    filtered_df = filtered_df[
        filtered_df["Country"] == selected_country
    ]

# Keep transactions belonging to the selected customers
filtered_df = filtered_df[
    filtered_df["Customer ID"].isin(filtered_rfm.index)
]


# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.header("Business Performance Overview")

total_revenue = filtered_df["TotalPrice"].sum()

total_customers = filtered_rfm.index.nunique()

total_transactions = filtered_df["Invoice"].nunique()

average_order_value = (
    total_revenue / total_transactions
    if total_transactions > 0 else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"£{total_revenue:,.2f}"
)

col2.metric(
    "Customers",
    f"{total_customers:,}"
)

col3.metric(
    "Transactions",
    f"{total_transactions:,}"
)

col4.metric(
    "Average Order Value",
    f"£{average_order_value:,.2f}"
)


# --------------------------------------------------
# REVENUE ANALYSIS
# --------------------------------------------------

st.header("Revenue Analytics")

left, right = st.columns(2)

with left:

    if not filtered_df.empty:

        monthly = filtered_df.copy()

        monthly["Month"] = (
            monthly["InvoiceDate"]
            .dt.to_period("M")
            .astype(str)
        )

        monthly_revenue = (
            monthly.groupby("Month")["TotalPrice"]
            .sum()
            .reset_index()
        )

        fig_monthly = px.line(
            monthly_revenue,
            x="Month",
            y="TotalPrice",
            markers=True,
            title="Monthly Revenue Trend",
            labels={
                "Month": "Month",
                "TotalPrice": "Revenue (£)"
            }
        )

        st.plotly_chart(
            fig_monthly,
            use_container_width=True
        )

    else:

        st.info("No revenue data available.")


with right:

    if not filtered_df.empty:

        country_revenue = (
            filtered_df.groupby("Country")["TotalPrice"]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig_country = px.bar(
            country_revenue,
            x="Country",
            y="TotalPrice",
            title="Top 10 Countries by Revenue",
            labels={
                "TotalPrice": "Revenue (£)"
            }
        )

        st.plotly_chart(
            fig_country,
            use_container_width=True
        )

    else:

        st.info("No country revenue data available.")


# --------------------------------------------------
# CUSTOMER SEGMENTATION
# --------------------------------------------------

st.header("Customer Segmentation Analysis")

left, right = st.columns(2)

with left:

    if not filtered_rfm.empty:

        cluster_counts = (
            filtered_rfm["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Customers")
        )

        cluster_counts["Cluster"] = (
            "Cluster " +
            cluster_counts["Cluster"].astype(str)
        )

        fig_clusters = px.bar(
            cluster_counts,
            x="Cluster",
            y="Customers",
            color="Cluster",
            title="Customer Distribution by Cluster"
        )

        st.plotly_chart(
            fig_clusters,
            use_container_width=True
        )

    else:

        st.info("No customer segments available.")


with right:

    if not filtered_rfm.empty:

        fig_pca = px.scatter(
            filtered_rfm.reset_index(),
            x="PC1",
            y="PC2",
            color="Cluster",
            hover_data=[
                "Customer ID",
                "Recency",
                "Frequency",
                "Monetary"
            ],
            title="Customer Segments (PCA)"
        )

        st.plotly_chart(
            fig_pca,
            use_container_width=True
        )

    else:

        st.info("No PCA visualisation available.")


# --------------------------------------------------
# CUSTOMER PROFILE
# --------------------------------------------------

st.header("Customer Segment Profiles")

if not filtered_rfm.empty:

    profile = filtered_rfm.groupby("Cluster").agg(
        Customer_Count=("Recency", "count"),
        Average_Recency=("Recency", "mean"),
        Average_Frequency=("Frequency", "mean"),
        Average_Monetary=("Monetary", "mean")
    ).round(2)

    st.dataframe(
        profile,
        use_container_width=True
    )

else:

    st.info("No customers match the selected filters.")


# --------------------------------------------------
# CUSTOMER RECORDS
# --------------------------------------------------

st.header("Customer Segmentation Records")

if not filtered_rfm.empty:

    display_data = filtered_rfm.reset_index()

    st.dataframe(
        display_data,
        use_container_width=True
    )

    # Download segmentation results
    csv_data = display_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Customer Segmentation CSV",
        data=csv_data,
        file_name="customer_segmentation_results.csv",
        mime="text/csv"
    )

else:

    st.info("No customer records available to display.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Customer Segmentation and Business Intelligence "
    "| RFM Analysis | K-Means Clustering | PCA"
)
