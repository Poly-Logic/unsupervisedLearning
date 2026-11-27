import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

data = pd.read_csv('csvs/cleaned.csv')

print(data.shape)
print(data.head())
data.info()
print(data.nunique().sort_values(ascending=False,).head(10))

#drop columns with the most nunique answers
data = data.drop(columns=['interview_physical_text', 'interview_mental_text'])
print(data['position'].head(10))

pos = data['position'].str.get_dummies(sep='|')
pos.columns = ['position_' + c for c in pos.columns]
print(pos.sum().sort_values(ascending=False))
data = data.drop(columns=['position'])

categorial_cols = data.columns.drop('age')
features = pd.get_dummies(data,columns=list(categorial_cols))
features = pd.concat([features,pos],axis=1)
print('Features:',features.shape)

features_scaled = MinMaxScaler().fit_transform(features)


pca = PCA()
features_pca = pca.fit_transform(features_scaled)
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
print('Variance PC1, PC2:', pca.explained_variance_ratio_[:2].round(3))
print('Components for 80 %:', np.argmax(cumulative_variance >= 0.8) + 1)

loadings = pd.DataFrame(pca.components_[:2].T, index=features.columns, columns=['PC1', 'PC2'])
print(loadings['PC1'].abs().sort_values(ascending=False).head(10))
print(loadings['PC2'].abs().sort_values(ascending=False).head(10))

for n_clusters in range(2, 11):
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    cluster_labels = kmeans.fit_predict(features_scaled)
    print(n_clusters, round(kmeans.inertia_, 1),
          round(silhouette_score(features_scaled, cluster_labels), 3),
          np.bincount(cluster_labels))

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
cluster_labels = kmeans.fit_predict(features_scaled)
features['cluster'] = cluster_labels 
cluster_means = features.groupby('cluster').mean().T
cluster_means['range'] = cluster_means.max(axis=1) - cluster_means.min(axis=1)
print(cluster_means.sort_values('range', ascending=False).head(25).round(2))

plt.scatter(features_pca[:, 0], features_pca[:, 1], c=cluster_labels, s=10)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.savefig('images/iteration_pca.png')
plt.close()

print ("debug done")