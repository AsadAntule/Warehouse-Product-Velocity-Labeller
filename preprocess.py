import pandas as pd
import numpy as np

products = pd.read_csv("/Users/asad/Desktop/ML CS/data/products.csv")
sales = pd.read_csv("/Users/asad/Desktop/ML CS/data/sales_ledger.csv")

print("PRODUCT DATA")
print(products.head())

print("\nSales Data")
print(sales.head())

print("Products Shape: ",products.shape)
print("Sales Shape: ",sales.shape)

grouped_sales = sales.groupby("product_id")
sales_count = grouped_sales.size()

print("\nTransaction Count")
print(sales_count.head(10))

sales["date"] = pd.to_datetime(sales["date"])
sales["month"] = sales["date"].dt.to_period("M")
print("\nSales Data With Month")
print(sales.head())
monthly_sales = sales.groupby(["product_id", "month"]).size()
monthly_frequency = monthly_sales.groupby(level="product_id").mean()
print("\nAverage Monthly Sales Frequency:")
print(monthly_frequency.head(10))

product_sales = sales.groupby("product_id")
average_unit_value = product_sales["unit_price"].mean()
print("\nAverage Unit Value:")
print(average_unit_value.head(10))

frequency_df = monthly_frequency.reset_index(name="sales_frequency")
value_df = average_unit_value.reset_index(
    name="average_unit_value"
)
sales_features = pd.merge(
    frequency_df,
    value_df,
    on="product_id"
)

final_data = pd.merge(
    products,
    sales_features,
    on="product_id"
)

print("\nFinal ML Dataset:")
print(final_data.head())

print("\nFinal Dataset Shape:")
print(final_data.shape)

print("\nMissing Values:")
print(final_data.isnull().sum())

print("\nDuplicate Records:")
print(final_data.duplicated().sum())

# Select required ML features
ml_dataset = final_data[
    [
        "product_id",
        "sales_frequency",
        "average_unit_value",
        "lead_time_days",
        "shelf_life_days"
    ]
]

# Rename average unit value
ml_dataset = ml_dataset.rename(
    columns={
        "average_unit_value": "unit_value"
    }
)
print("\nFinal ML Dataset:")
print(ml_dataset.head())

print("\nML Dataset Shape:")
print(ml_dataset.shape)

ml_dataset.to_csv(
    "data/ml_dataset.csv",
    index=False
)

print("\nML dataset saved successfully!")