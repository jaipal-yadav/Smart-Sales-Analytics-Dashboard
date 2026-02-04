import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. Load dataset
# =========================
df = pd.read_csv("train.csv")

print("\n========== BASIC INFO ==========")
print("Shape:", df.shape)
print(df.head())

# Convert dates
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)

# =========================
# 2. TOTAL SALES
# =========================
print("\n========== SALES SUMMARY ==========")
print("Total Sales:", round(df["Sales"].sum(), 2))
print("Average Sales:", round(df["Sales"].mean(), 2))


# =========================
# 3. SALES BY CATEGORY
# =========================
print("\n========== SALES BY CATEGORY ==========")
category_sales = df.groupby("Category")["Sales"].sum()
print(category_sales)

category_sales.plot(kind="bar")
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Sales")
plt.show(block=False)
plt.pause(2)
plt.close()


# =========================
# 4. TOP 5 PRODUCTS
# =========================
print("\n========== TOP 5 PRODUCTS ==========")
top_products = df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(5)
print(top_products)


# =========================
# 5. SALES BY REGION
# =========================
print("\n========== SALES BY REGION ==========")
region_sales = df.groupby("Region")["Sales"].sum()
print(region_sales)

region_sales.plot(kind="bar")
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.show(block=False)
plt.pause(2)
plt.close()


# =========================
# 6. MONTHLY SALES TREND
# =========================
print("\n========== MONTHLY SALES TREND ==========")

df["Month"] = df["Order Date"].dt.to_period("M")
monthly_sales = df.groupby("Month")["Sales"].sum()

monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show(block=False)
plt.pause(2)
plt.close()



print("\n========== SALES BY STATE (TOP 10) ==========")

state_sales = df.groupby("State")["Sales"].sum().sort_values(ascending=False).head(10)
print(state_sales)

state_sales.plot(kind="bar")
plt.title("Top 10 States by Sales")
plt.xlabel("State")
plt.ylabel("Sales")
plt.show(block=False)
plt.pause(2)
plt.close()



print("\n========== SALES BY SEGMENT ==========")

segment_sales = df.groupby("Segment")["Sales"].sum()
print(segment_sales)

segment_sales.plot(kind="bar")
plt.title("Sales by Segment")
plt.xlabel("Segment")
plt.ylabel("Sales")
plt.show(block=False)
plt.pause(2)
plt.close()

print("\n========== TOP 5 CUSTOMERS ==========")

top_customers = df.groupby("Customer Name")["Sales"].sum().sort_values(ascending=False).head(5)
print(top_customers)


print("\n========== SALES BY SUB-CATEGORY ==========")

subcat_sales = df.groupby("Sub-Category")["Sales"].sum().sort_values(ascending=False)

print(subcat_sales)

subcat_sales.plot(kind="bar", figsize=(10,5))
plt.title("Sales by Sub-Category")
plt.xlabel("Sub-Category")
plt.ylabel("Sales")
plt.show(block=False)
plt.pause(2)
plt.close()


# =========================
# SAVE RESULTS TO FILES
# =========================

category_sales.to_csv("category_sales.csv")
region_sales.to_csv("region_sales.csv")
state_sales.to_csv("state_sales.csv")
segment_sales.to_csv("segment_sales.csv")
subcat_sales.to_csv("subcategory_sales.csv")

print("\nReports saved as CSV files ✅")


print("\n========== BUSINESS INSIGHTS ==========")

print("Best Category:", category_sales.idxmax())
print("Worst Category:", category_sales.idxmin())

print("Best Region:", region_sales.idxmax())
print("Worst Region:", region_sales.idxmin())

print("Best Segment:", segment_sales.idxmax())

print("Top Customer:", top_customers.idxmax())
print("Top Product:", top_products.idxmax())
