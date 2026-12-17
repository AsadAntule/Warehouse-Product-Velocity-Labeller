import numpy as np
import pandas as pd
import os


np.random.seed(42)
os.makedirs("data", exist_ok=True)

product_ids = [
    f"P{i:03d}" for i in range(1, 601)
]


group_labels = np.random.choice(
    ["Fast", "Medium", "Slow"],
    size=600,
    p=[0.25, 0.45, 0.30]
)


unit_values = np.random.uniform(
    20, 10000, 600
)

lead_times = np.random.randint(
    1, 16, 600
)

shelf_lives = np.random.randint(
    7, 731, 600
)


products = pd.DataFrame({
    "product_id": product_ids,
    "unit_value": unit_values.round(2),
    "lead_time_days": lead_times,
    "shelf_life_days": shelf_lives,
    "group_label": group_labels
})


products.to_csv(
    "data/products.csv",
    index=False
)


print("Product dataset created successfully!")

print("\nFirst 5 products:")
print(products.head())

print("\nDataset Shape:")
print(products.shape)

print("\nGroup Distribution:")
print(products["group_label"].value_counts())

print("\nDataset saved at: data/products.csv")
