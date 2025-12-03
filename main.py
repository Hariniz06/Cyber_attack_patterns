from preprocess import load_and_preprocess
from train_model import train_kmeans
from visualize import visualize_clusters
import pandas as pd

# Step 1: Load and preprocess data
path = "../data/nsl_kdd.csv"
X, y = load_and_preprocess(path)
print("✅ Preprocessing complete.\n")

try:
    # Step 2: Train model
    print("🚀 Training K-Means model...")
    labels, model, score = train_kmeans(X)
    print(f"✅ Model trained successfully! Silhouette Score: {score:.3f}\n")

    # Step 3: Visualize clusters
    print("📊 Generating visualization...")
    visualize_clusters(X, labels)

    # Step 4: Show cluster-to-attack type mapping
    print("\n=== Cluster-to-Attack Mapping ===")
    cluster_mapping = pd.crosstab(index=y, columns=labels)
    print(cluster_mapping)
    cluster_mapping.to_csv("../models/cluster_mapping.csv")
    print("\n✅ Cluster mapping saved to 'models/cluster_mapping.csv'")

except Exception as e:
    print("❌ Error during training or visualization:", e)
