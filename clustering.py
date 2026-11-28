import pandas as pd
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from scipy.spatial.distance import cdist
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.cluster import KMeans
from sklearn import mixture
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


features = pd.read_csv('csvs/features.csv')
#print('Features:', features.shape)
#print(features.head())
#print(features.describe().T[['min', 'max']].drop_duplicates())

pca = PCA()
X_pca = pca.fit_transform(features)
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)
#print(explained_variance[:5].round(3))
#print(cumulative_variance.round(3))
n_components = np.argmax(cumulative_variance >= 0.8) + 1
#print('Components for 80 %:', n_components)

plt.bar(range(1, len(explained_variance) + 1), explained_variance, label='einzeln')
plt.step(range(1, len(explained_variance) + 1), cumulative_variance, where='mid', color='black', label='kumuliert')
plt.xlabel('Hauptkomponente')
plt.ylabel('Anteil erklärter Varianz')
plt.legend()
plt.savefig('images/pca_variance.png')
plt.close()

loadings = pd.DataFrame(pca.components_[:2].T, index=features.columns, columns=['PC1', 'PC2'])
#print(loadings.sort_values('PC1').round(2).head(6))
#print(loadings.sort_values('PC1').round(2).tail(6))
print(loadings.sort_values('PC2').round(2).head(6))
#print(loadings.sort_values('PC2').round(2).tail(6))

mds = MDS(n_components=2, random_state=0)
X_mds = mds.fit_transform(features)
print('Stress MDS:', round(mds.stress_, 1))

distances_original = cdist(features, features)
distances_mds = cdist(X_mds, X_mds)
distances_pca = cdist(X_pca[:, :2], X_pca[:, :2])
total_distance = np.sum(distances_original ** 2)
stress_mds = np.sqrt(np.sum((distances_original - distances_mds) ** 2) / total_distance)
stress_pca = np.sqrt(np.sum((distances_original - distances_pca) ** 2) / total_distance)
print('Normalized stress MDS:', round(stress_mds, 3))
#print('Normalized stress PCA:', round(stress_pca, 3))

for n_neighbors in [10, 20, 30]:
    lle = LocallyLinearEmbedding(n_components=2, n_neighbors=n_neighbors, random_state=0)
    X_lle = lle.fit_transform(features)
    print('LLE neighbors:', n_neighbors, 'error:', lle.reconstruction_error_)
lle = LocallyLinearEmbedding(n_components=2, n_neighbors=20, random_state=0)
X_lle = lle.fit_transform(features)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], s=10)
axes[0].set_title('PCA')
axes[1].scatter(X_mds[:, 0], X_mds[:, 1], s=10)
axes[1].set_title('MDS')
axes[2].scatter(X_lle[:, 0], X_lle[:, 1], s=10)
axes[2].set_title('LLE')
plt.savefig('images/projections.png')
plt.close()

X_reduced = X_pca[:, :n_components]
print('Components:', X_reduced.shape)

scores = []
for n_clusters in range(2, 11):
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    labels_kmeans = kmeans.fit_predict(X_reduced)
    gmm = mixture.GaussianMixture(n_components=n_clusters, random_state=0)
    labels_gmm = gmm.fit_predict(X_reduced)
    agglo = AgglomerativeClustering(n_clusters=n_clusters)
    labels_ward = agglo.fit_predict(X_reduced)
    scores.append([n_clusters, kmeans.inertia_,
                   silhouette_score(X_reduced, labels_kmeans),
                   silhouette_score(X_reduced, labels_gmm),
                   silhouette_score(X_reduced, labels_ward),
                   gmm.bic(X_reduced)])
scores = pd.DataFrame(scores, columns=['k', 'inertia', 'sil_kmeans', 'sil_gmm', 'sil_ward', 'bic'])
print(scores.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(scores['k'], scores['inertia'], marker='o')
axes[0].set_xlabel('Anzahl der Cluster k')
axes[0].set_ylabel('Zielfunktion (Inertia)')
axes[1].plot(scores['k'], scores['sil_kmeans'], marker='o', label='k-Means')
axes[1].plot(scores['k'], scores['sil_gmm'], marker='o', label='GMM')
axes[1].plot(scores['k'], scores['sil_ward'], marker='o', label='Ward')
axes[1].set_xlabel('Anzahl der Cluster k')
axes[1].set_ylabel('Silhouetten-Score')
axes[1].legend()
plt.savefig('images/cluster_count.png')
plt.close()