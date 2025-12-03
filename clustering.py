from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

def perform_kmeans(X, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X)
    labels = kmeans.labels_

    score = silhouette_score(X, labels)
    print(f"Silhouette Score: {score:.3f}")

    # Save model
    joblib.dump(kmeans, "../models/kmeans_model.pkl")
    return labels
