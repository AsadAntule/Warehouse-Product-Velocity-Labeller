import streamlit as st
import joblib 
import pandas as pd


kmeans = joblib.load("models/kmeans_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.title("Warehouse Product Velocity Labeller")

st.write("Classify warehouse products using KMeans Clustering.")

st.header("Enter Product Details")
sales_frequency = st.number_input(
    "Monthly Sales Frequency",
    min_value=0.0,
    value=30.0
)

unit_value = st.number_input(
    "Unit Value",
    min_value=0.0,
    value=1000.0
)

lead_time = st.number_input(
    "Lead Time (Days)",
    min_value=1,
    value=5
)

shelf_life = st.number_input(
    "Shelf Life (Days)",
    min_value=1,
    value=365
)

predict_button = st.button("Predict Product Velocity")

cluster_mapping = {
    1: "Slow Movers",
    2: "Medium Movers",
    0: "Fast Movers"
}

if predict_button:
    input_data = pd.DataFrame({
        "sales_frequency": [sales_frequency],
        "unit_value": [unit_value],
        "lead_time_days": [lead_time],
        "shelf_life_days": [shelf_life]
    })

    scaled_input = scaler.transform(input_data)

    predicted_cluster = kmeans.predict(scaled_input)
    cluster_id = predicted_cluster[0]

    velocity_group = cluster_mapping[cluster_id]
    st.success(f"Product Category: {velocity_group}")

    if velocity_group == "Fast Movers":
        recommendation = "Maintain higher stock levels."

    elif velocity_group == "Medium Movers":
        recommendation = "Maintain moderate stock levels."

    else:
        recommendation = "Avoid unnecessary overstocking."

    st.info(f"Stock Recommendation: {recommendation}")

    