import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

# ======================
# TITLE
# ======================
st.title("🚀 Smart Sales Analytics Dashboard")
st.write("Interactive Business Intelligence System")

# ======================
# LOAD DATA
# ======================
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    return df

df = load_data()

# ======================
# SIDEBAR FILTERS
# ======================
st.sidebar.header("🔍 Filters")

region = st.sidebar.multiselect(
    "Region",
    df["Region"].unique(),
    default=df["Region"].unique()
)

category = st.sidebar.multiselect(
    "Category",
    df["Category"].unique(),
    default=df["Category"].unique()
)

date_range = st.sidebar.date_input(
    "Date Range",
    [df["Order Date"].min(), df["Order Date"].max()]
)

filtered = df[
    (df["Region"].isin(region)) &
    (df["Category"].isin(category)) &
    (df["Order Date"] >= pd.to_datetime(date_range[0])) &
    (df["Order Date"] <= pd.to_datetime(date_range[1]))
]

# ======================
# KPI SECTION
# ======================
st.subheader("📌 Key Metrics")

c1, c2, c3, c4 = st.columns(4)

total_sales = filtered["Sales"].sum()
avg_sales = filtered["Sales"].mean()
orders = len(filtered)
customers = filtered["Customer Name"].nunique()

c1.metric("Total Sales", f"${total_sales:,.0f}")
c2.metric("Average Sales", f"${avg_sales:,.0f}")
c3.metric("Orders", orders)
c4.metric("Customers", customers)

# ======================
# CHARTS SECTION
# ======================
col1, col2 = st.columns(2)

# Category chart
with col1:
    st.subheader("Sales by Category")
    cat = filtered.groupby("Category")["Sales"].sum()
    fig, ax = plt.subplots()
    cat.plot(kind="bar", ax=ax)
    st.pyplot(fig)

# Region chart
with col2:
    st.subheader("Sales by Region")
    reg = filtered.groupby("Region")["Sales"].sum()
    fig, ax = plt.subplots()
    reg.plot(kind="bar", ax=ax)
    st.pyplot(fig)


# ======================
# MONTHLY TREND
# ======================
st.subheader("Monthly Trend")

filtered["Month"] = filtered["Order Date"].dt.to_period("M")
monthly = filtered.groupby("Month")["Sales"].sum()

fig, ax = plt.subplots(figsize=(10,4))
monthly.plot(ax=ax)
st.pyplot(fig)


# ======================
# TOP PRODUCTS
# ======================
st.subheader("🔥 Top 5 Products")

top_products = (
    filtered.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
)

st.bar_chart(top_products)


# ======================
# SMART INSIGHTS (cool feature)
# ======================
st.subheader("🧠 Smart Insights")

best_region = reg.idxmax()
best_category = cat.idxmax()

st.success(f"Highest Sales Region: {best_region}")
st.success(f"Best Performing Category: {best_category}")


# ======================
# DOWNLOAD BUTTON
# ======================
st.subheader("Download Data")

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇ Download Filtered Data",
    csv,
    "filtered_sales.csv",
    "text/csv"
)


# ======================
# DATA TABLE
# ======================
st.subheader("Raw Data Preview")
st.dataframe(filtered)


# ======================
# 📈 SALES FORECAST (ML)
# ======================
from sklearn.linear_model import LinearRegression
import numpy as np

st.subheader("🔮 Future Sales Prediction (ML Forecast)")

# Monthly aggregation
monthly_df = filtered.copy()
monthly_df["Month"] = monthly_df["Order Date"].dt.to_period("M")
monthly_sales = monthly_df.groupby("Month")["Sales"].sum().reset_index()

monthly_sales["Month"] = monthly_sales["Month"].astype(str)

# Convert month index to numbers
monthly_sales["t"] = np.arange(len(monthly_sales))

X = monthly_sales[["t"]]
y = monthly_sales["Sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next 6 months

future_periods = st.slider("Months to Predict", 1, 12, 6)

future_t = np.arange(len(monthly_sales), len(monthly_sales) + future_periods)

future_df = pd.DataFrame({"t": future_t})
future_pred = model.predict(future_df)


# ======================
# Model Accuracy
# ======================
r2 = model.score(X, y)
st.write(f"Model R² Score: {r2:.3f}")


# ======================
# Month labels (for clean x-axis)
# ======================
actual_months = monthly_sales["Month"].astype(str)

future_months = pd.date_range(
    start=pd.to_datetime(actual_months.iloc[-1]) + pd.offsets.MonthBegin(),
    periods=future_periods,
    freq="M"
).strftime("%Y-%m")


# ======================
# Plot Forecast
# ======================
fig, ax = plt.subplots(figsize=(10,4))

ax.plot(actual_months, y, label="Actual Sales")
ax.plot(list(actual_months) + list(future_months),
        list(y) + list(future_pred),
        linestyle="--",
        label="Predicted Sales")

ax.set_title("Sales Forecast")
ax.set_xlabel("Month")
ax.set_ylabel("Sales")
ax.legend()

st.pyplot(fig)

st.info("Prediction powered by Linear Regression model")
