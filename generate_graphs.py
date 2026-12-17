import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("graphs", exist_ok=True)

data = pd.read_csv("data/ml_dataset.csv")

colors = {
    "Fast Movers": "green",
    "Medium Movers": "orange",
    "Slow Movers": "red"
}

group_counts = data["velocity_group"].value_counts()

fig1, ax1 = plt.subplots(figsize=(9, 6))

bars = ax1.bar(
    group_counts.index,
    group_counts.values,
    color=[colors[group] for group in group_counts.index]
)

ax1.set_title("Product Distribution Across Velocity Groups")
ax1.set_xlabel("Velocity Groups")
ax1.set_ylabel("Number of Products")

ax1.bar_label(bars, padding=3)

fig1.tight_layout()

fig1.savefig(
    "graphs/cluster_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

fig2, ax2 = plt.subplots(figsize=(10, 6))

for group, color in colors.items():

    cluster_data = data[data["velocity_group"] == group]

    ax2.scatter(
        cluster_data["sales_frequency"],
        cluster_data["unit_value"],
        color=color,
        label=group,
        alpha=0.7,
        s=45
    )

ax2.set_title("Warehouse Product Velocity Clusters")
ax2.set_xlabel("Monthly Sales Frequency")
ax2.set_ylabel("Unit Value")

ax2.legend(title="Velocity Groups")
ax2.grid(True, alpha=0.3)

fig2.tight_layout()

fig2.savefig(
    "graphs/cluster_scatter_plot.png",
    dpi=300,
    bbox_inches="tight"
)

print("Both graphs saved successfully!")
print("Opening graph windows...")

plt.show()
