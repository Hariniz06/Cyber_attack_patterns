import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

def visualize_clusters(X, labels):
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X)

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=reduced[:,0], y=reduced[:,1], hue=labels, palette='tab10', s=40)
    plt.title("Network Traffic Clusters")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.show()
