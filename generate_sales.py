
import numpy as np
import pandas as pd

np.random.seed(42)

products = pd.read_csv("data/products.csv")

print("Product dataset loaded successfully!")

months = [
    "2026-09",
    "2026-10",
    "2026-11"
]


sales_records = []

for _, product in products.iterrows():

    product_id = product["product_id"]
    unit_value = product["unit_value"]
    group = product["group_label"]

    # Decide monthly transaction frequency
    if group == "Fast":
        min_sales, max_sales = 60, 100

    elif group == "Medium":
        min_sales, max_sales = 25, 59

    else:
        min_sales, max_sales = 5, 24

    # Generate transactions for each month
    for month in months:

        transaction_count = np.random.randint(
            min_sales,
            max_sales + 1
        )

        for _ in range(transaction_count):

            # Generate a random transaction date
            date = pd.to_datetime(
                month + "-01"
            ) + pd.Timedelta(
                days=int(np.random.randint(0, 28))
            )

            # Generate quantity sold
            quantity = np.random.randint(1, 11)

            # Generate a slightly varying selling price
            unit_price = unit_value * np.random.uniform(
                0.95, 1.05
            )

            # Store transaction
            sales_records.append({
                "product_id": product_id,
                "date": date,
                "quantity": quantity,
                "unit_price": round(unit_price, 2)
            })


sales_df = pd.DataFrame(sales_records)


sales_df.to_csv(
    "data/sales_ledger.csv",
    index=False
)


print("\nSales ledger generated successfully!")

print("\nFirst 10 transactions:")
print(sales_df.head(10))

print("\nSales Ledger Shape:")
print(sales_df.shape)

print("\nTotal Transactions:")
print(len(sales_df))

print("\nUnique Products:")
print(sales_df["product_id"].nunique())

print("\nSales ledger saved at: data/sales_ledger.csv")
