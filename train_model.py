from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

def train_kmeans(X, n_clusters=5):
    model = KMeans(n_clusters=n_clusters, random_state=42)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)

    # Save trained model
    joblib.dump(model, "../models/kmeans_model.pkl")

    return labels, model, score
