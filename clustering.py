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
from scipy.cluster.hierarchy import ward, dendrogram
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.feature_extraction.text import TfidfVectorizer
import seaborn as sns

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
#print(loadings.sort_values('PC2').round(2).head(6))
#print(loadings.sort_values('PC2').round(2).tail(6))

mds = MDS(n_components=2, random_state=0)
X_mds = mds.fit_transform(features)
#print('Stress MDS:', round(mds.stress_, 1))

distances_original = cdist(features, features)
distances_mds = cdist(X_mds, X_mds)
distances_pca = cdist(X_pca[:, :2], X_pca[:, :2])
total_distance = np.sum(distances_original ** 2)
stress_mds = np.sqrt(np.sum((distances_original - distances_mds) ** 2) / total_distance)
stress_pca = np.sqrt(np.sum((distances_original - distances_pca) ** 2) / total_distance)
#print('Normalized stress MDS:', round(stress_mds, 3))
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
#print('Components:', X_reduced.shape)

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
#print(scores.round(3))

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



linkage_matrix = ward(X_reduced)
plt.figure(figsize=(10, 4))
dendrogram(linkage_matrix, p=5, truncate_mode='level', no_labels=True)
plt.ylabel('Cluster-Distanz')
plt.savefig('images/dendrogram.png')
plt.close()
#print('Last merges:', linkage_matrix[-6:, 2].round(2))

n_clusters = 3
labels_kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(X_reduced)
gmm = mixture.GaussianMixture(n_components=n_clusters, random_state=0)
labels_gmm = gmm.fit_predict(X_reduced)
labels_ward = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(X_reduced)
comparison = pd.DataFrame({'kmeans': labels_kmeans, 'gmm': labels_gmm, 'ward': labels_ward})
#print(comparison['kmeans'].value_counts().sort_index())
#print(comparison.groupby('kmeans')['ward'].value_counts().unstack())
#print(comparison.groupby('kmeans')['gmm'].value_counts().unstack())

probabilities = gmm.predict_proba(X_reduced)
#print('GMM above 0.9:', (probabilities.max(axis=1) > 0.9).mean().round(3))

for seed in range(5):
    seed_labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(X_reduced)
    comparison['seed'] = seed_labels
    #print(seed, np.bincount(seed_labels))
    #print(comparison.groupby('kmeans')['seed'].value_counts().unstack())

# new numbers: 1 = open, 2 = closed, 3 = unsure
comparison['cluster'] = comparison['kmeans'].map({0: 1, 2: 2, 1: 3})

data = pd.read_csv('csvs/cleaned.csv')
data['cluster'] = comparison['cluster']
features['cluster'] = comparison['cluster']
#print(data['cluster'].value_counts().sort_index())
#print((data['cluster'].value_counts(normalize=True).sort_index() * 100).round(1))

profile = features.groupby('cluster').mean().T
profile['total'] = features.drop(columns=['cluster']).mean()
profile['range'] = profile[[1, 2, 3]].max(axis=1) - profile[[1, 2, 3]].min(axis=1)
#print((profile.sort_values('range', ascending=False) * 100).round(0))

features_only = features.drop(columns=['cluster'])
selector = SelectKBest(chi2, k=10)
selector.fit(features_only, features['cluster'])
chi2_table = pd.DataFrame({'feature': features_only.columns, 'chi2': selector.scores_, 'p': selector.pvalues_})
#print(chi2_table.sort_values('chi2', ascending=False).head(10).round(4))
mutual_info = mutual_info_classif(features_only, features['cluster' ], discrete_features=True , random_state=0)
#print(pd.Series(mutual_info, index=features_only.columns).sort_values(ascending=False).head(10).round(3))

#print(data.groupby('cluster')['age'].describe().round(1))
for column in ['gender', 'current_disorder', 'diagnosis_professional', 'treatment', 'remote',
               'company_size', 'tech_company', 'country_work', 'career_harm',
               'coworkers_negative', 'interview_mental', 'family_open', 'bad_response']:
    crosstab = data.groupby('cluster')[column].value_counts(normalize=True).unstack().T
    #print(column)
    #print((crosstab * 100).round(0))

texts = data['interview_mental_text'].fillna( '')
tfidf = TfidfVectorizer(stop_words='english', min_df=5 )
tfidf_matrix = tfidf.fit_transform(texts)
tfidf_table = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out())
tfidf_means = tfidf_table.groupby(data['cluster'].values).mean()
for cluster in [1,  2, 3]:
    top_terms = tfidf_means.loc[cluster].sort_values(ascending=False)
    #print(cluster, list(top_terms.head(12).index))

offers =  ['emp_benefits', 'emp_discussed', 'emp_resources', 'emp_anonymity']
data['offers_index'] = (data[offers] == 'Yes').sum(axis=1)
#print(data.groupby('cluster')['offers_index'].mean().round(2))
#print('Offers total:', round(data['offers_index'].mean(), 2))

heatmap_labels = {'emp_supervisor_Yes': 'Würde mit Vorgesetzten sprechen: ja',
                  'emp_supervisor_Maybe': 'Würde mit Vorgesetzten sprechen: vielleicht',
                  'emp_supervisor_No': 'Würde mit Vorgesetzten sprechen: nein',
                  'emp_coworkers_No': 'Würde im Kollegenkreis sprechen: nein',
                  'emp_consequence_mental_No': 'Erwartet negative Folgen: nein',
                  'emp_consequence_mental_Yes': 'Erwartet negative Folgen: ja',
                  'emp_serious_Yes': 'Arbeitgeber nimmt das Thema ernst: ja',
                  'emp_anonymity_I don\'t know': 'Schutz der Anonymität: weiß nicht',
                  'emp_discussed_No': 'Thema nie formell besprochen',
                  'emp_resources_Yes': 'Informationsangebote vorhanden: ja',
                  'emp_leave_Very difficult': 'Freistellung sehr schwierig' }
heatmap_data = profile.loc[list(heatmap_labels.keys()), [1, 2, 3, 'total']] * 100
heatmap_data.index = [heatmap_labels[name] for name in heatmap_data.index]
heatmap_data.columns = ['Cluster 1', 'Cluster 2', 'Cluster 3', 'Gesamt']
#print(heatmap_data.round(0))
plt.figure(figsize=(8, 4))
sns.heatmap(heatmap_data, annot=True, fmt='.0f')
plt.tight_layout()
plt.savefig('images/profile_heatmap.png')
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for cluster in [1, 2, 3]:
    cluster_mask = (data['cluster'] == cluster).values
    axes[0].scatter(X_pca[cluster_mask, 0], X_pca[cluster_mask, 1], s=10, label='Cluster ' + str(cluster))
    axes[1].scatter(X_mds[cluster_mask, 0], X_mds[cluster_mask, 1], s=10, label='Cluster ' + str(cluster))
axes[0].set_xlabel('Hauptkomponente 1')
axes[0].set_ylabel('Hauptkomponente 2')
axes[0].set_title('PCA')
axes[1].set_xlabel('Dimension 1')
axes[1].set_ylabel('Dimension 2')
axes[1].set_title('MDS')
axes[0].legend()
axes[1].legend()
plt.savefig('images/clusters_2d.png')
plt.close()