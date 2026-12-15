
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.decomposition import PCA

# Create output folder
os.makedirs("output", exist_ok=True)

# 1. Load dataset
df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    low_memory=False
)

print("Dataset loaded successfully")
print(df.head())
print(df.columns.tolist())

# 2. Data cleaning
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

df["Global_active_power"] = pd.to_numeric(
    df["Global_active_power"],
    errors="coerce"
)

df = df.dropna(subset=["datetime", "Global_active_power"])
df = df[df["Global_active_power"] >= 0]

# 3. Create daily hourly profiles
df["date"] = df["datetime"].dt.date
df["hour"] = df["datetime"].dt.hour

data = df.pivot_table(
    index="date",
    columns="hour",
    values="Global_active_power",
    aggfunc="mean"
)

data = data.reindex(columns=range(24))
data = data.fillna(data.median())
data = data.dropna()

print("Daily profiles:", data.shape)

# 4. Standard Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# 5. K-Means Clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X_scaled)
data["cluster"] = labels

# 6. Evaluate clustering
sil = silhouette_score(X_scaled, labels)
db = davies_bouldin_score(X_scaled, labels)
ch = calinski_harabasz_score(X_scaled, labels)

print("\nClustering Evaluation")
print("Silhouette Score:", sil)
print("Davies Bouldin Score:", db)
print("Calinski Harabasz Score:", ch)

# 7. PCA Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=labels,
    palette="viridis"
)

plt.title("K-Means Clustering - PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.tight_layout()
plt.savefig("output/clustering_pca.png")
plt.show()

# 8. Cluster consumption profiles
plt.figure(figsize=(12, 6))

for cluster in sorted(np.unique(labels)):
    profile = data[data["cluster"] == cluster].drop(
        columns="cluster"
    ).mean()

    plt.plot(
        range(24),
        profile,
        marker="o",
        label=f"Cluster {cluster}"
    )

plt.title("Average Daily Electricity Consumption")
plt.xlabel("Hour of Day")
plt.ylabel("Global Active Power (kW)")
plt.xticks(range(24))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("output/cluster_profiles.png")
plt.show()

# 9. Save results
data.to_csv("output/clustering_results.csv")

print("\nClustering completed successfully!")
print("Results saved in output folder.")

