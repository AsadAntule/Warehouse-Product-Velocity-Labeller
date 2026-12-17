import pandas as pd
import numpy as np 
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = pd.read_csv("/Users/asad/Desktop/MLCS/data/ml_dataset.csv")

features = data[
    [
        "sales_frequency",
        "unit_value",
        "lead_time_days",
        "shelf_life_days"
    ]
]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

print("\nFirst 5 Scaled Rows:")
print(scaled_features[:5])

print("\nScaled Feature Means:")
print(scaled_features.mean(axis=0))

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(scaled_features)
data["cluster"] = cluster_labels

print("\nCluster Distribution:")
print(data["cluster"].value_counts().sort_index())


cluster_profiles = data.groupby("cluster")[
    [
        "sales_frequency",
        "unit_value",
        "lead_time_days",
        "shelf_life_days"
    ]
].mean()

print("\nCluster Profiles:")
print(cluster_profiles)

sorted_clusters = cluster_profiles["sales_frequency"].sort_values()

cluster_mapping = {
    sorted_clusters.index[0]: "Slow Movers",
    sorted_clusters.index[1]: "Medium Movers",
    sorted_clusters.index[2]: "Fast Movers"
}

data["velocity_group"] = data["cluster"].map(cluster_mapping)
data.to_csv("data/ml_dataset.csv", index=False)

print("\nCluster Data Saved Successfully!")
print("\nVelocity Group Distribution:")
print(data["velocity_group"].value_counts())

joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and Scaler Saved Successfully!")


joblib.dump(cluster_mapping, "models/cluster_mapping.pkl")
print("Cluster Mapping Saved Successfully!")