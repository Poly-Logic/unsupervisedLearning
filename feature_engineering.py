import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from sklearn.feature_selection import VarianceThreshold
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn import mixture

data = pd.read_csv('csvs/cleaned.csv')

#print(data.shape)
#print(data.head())
data.info()
#print(data.nunique().sort_values(ascending=False,).head(10))

#drop columns with the most nunique answers
data = data.drop(columns=['interview_physical_text', 'interview_mental_text'])
#print(data['position'].head(10))

pos = data['position'].str.get_dummies(sep='|')
pos.columns = ['position_' + c for c in pos.columns]
#print(pos.sum().sort_values(ascending=False))
data = data.drop(columns=['position'])

categorial_cols = data.columns.drop('age')
features = pd.get_dummies(data,columns=list(categorial_cols))
features = pd.concat([features,pos],axis=1)
#print('Features:',features.shape)

features_scaled = MinMaxScaler().fit_transform(features)


pca = PCA()
features_pca = pca.fit_transform(features_scaled)
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
#print('Variance PC1, PC2:', pca.explained_variance_ratio_[:2].round(3))
#print('Components for 80 %:', np.argmax(cumulative_variance >= 0.8) + 1)

loadings = pd.DataFrame(pca.components_[:2].T, index=features.columns, columns=['PC1', 'PC2'])
#print(loadings['PC1'].abs().sort_values(ascending=False).head(10))
#print(loadings['PC2'].abs().sort_values(ascending=False).head(10))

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
#print(cluster_means.sort_values('range', ascending=False).head(25).round(2))

plt.scatter(features_pca[:, 0], features_pca[:, 1], c=cluster_labels, s=10)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.savefig('images/iteration_pca.png')
plt.close()

data = pd.read_csv('csvs/cleaned.csv')

emp_cols = [col for col in data.columns if col.startswith('emp_')]
#print(emp_cols)
for col in emp_cols:
    print(data[col].value_counts())

emp_dummies = pd.get_dummies(data[emp_cols]).astype(int)
#print('Features:', emp_dummies.shape)

X_scaled = pd.DataFrame(MinMaxScaler().fit_transform(emp_dummies), columns=emp_dummies.columns)
#print(X_scaled.describe().T[['min', 'max']].drop_duplicates())

#print(X_scaled.var().sort_values().head(8).round(3))
selector = VarianceThreshold(threshold=0.05)
selector.fit(X_scaled)
#print('Removed:', list(X_scaled.columns[~selector.get_support()]))
X_scaled = X_scaled[X_scaled.columns[selector.get_support()]]
#print('Features:', X_scaled.shape)

corr_matrix = X_scaled.corr(method='pearson')
plt.figure(figsize=(14, 12))
sns.heatmap(corr_matrix)
plt.tight_layout()
plt.savefig('images/correlation.png')
plt.close()

# dummies of the same question are negatively correlated by construction, so only compare across questions
question_of = {}
for col in emp_cols:
    for dummy_name in X_scaled.columns:
        if dummy_name.startswith(col + '_'):
            question_of[dummy_name] = col

pair_rows = []
corr_cols = corr_matrix.columns
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        if question_of[corr_cols[i]] != question_of[corr_cols[j]]:
            pair_rows.append([corr_cols[i], corr_cols[j], corr_matrix.iloc[i, j]])
pairs = pd.DataFrame(pair_rows, columns=['a', 'b', 'r'])
#print(pairs.sort_values('r', ascending=False).head(8))
#print( 'Above 0.8:', (pairs['r'].abs() > 0.8).sum())

X_scaled.to_csv('csvs/features.csv', index=False)


#print('Experiment 1: feature selection')
feature_sets = {'employer only': emp_cols,
                'employer + attitude': emp_cols + ['career_harm', 'coworkers_negative',  'interview_mental'],
                'employer + company': emp_cols + ['company_size', 'tech_company'],
                'employer + health': emp_cols + ['current_disorder', 'diagnosis_professional', 'treatment']}
for set_name, set_columns in feature_sets.items():
    X_test = pd.get_dummies(data[set_columns].astype(str)).astype(int)
    silhouettes = []
    for n_clusters in [2, 3, 4, 5]:
        test_labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(X_test)
        silhouettes.append(round(silhouette_score(X_test, test_labels), 3))
    #print(set_name, X_test.shape[1], silhouettes)


#print('Experiment 2: scaling with age')
X_with_age = pd.get_dummies(data[emp_cols]).astype(int)
X_with_age['age'] = data['age']
for scaler_name, scaler in [('none', None), ('MinMax', MinMaxScaler()), ('Standard', StandardScaler())]:
    X_test = X_with_age.values if scaler is None else scaler.fit_transform(X_with_age)
    test_labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_test )
    mean_age = pd.Series(data['age'].values).groupby(test_labels).mean().round(1).values
    #print(scaler_name, round(silhouette_score(X_test, test_labels), 3), np.bincount(test_labels), mean_age)

#print('Experiment 3: principal components')
X_pca = PCA().fit_transform(X_scaled)
for n_components in [2, 5, 10, 15,39]:
    X_reduced = X_pca[:, :n_components]
    silhouettes = []
    for n_clusters in [2, 3, 4, 5]:
        labels_kmeans =KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(X_reduced)
        labels_agglo = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(X_reduced)
        labels_gmm = mixture.GaussianMixture(n_components=n_clusters, random_state=0).fit_predict(X_reduced)
        silhouettes.append([round(silhouette_score(X_reduced, labels_kmeans), 3),
                            round(silhouette_score(X_reduced, labels_agglo), 3),
                            round(silhouette_score(X_reduced, labels_gmm), 3)])
    #äprint(n_components, silhouettes)

labels_pc2 = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_pca[:, :2])
labels_pc15 = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_pca[:, :15])
comparison = pd.DataFrame({'pc2': labels_pc2, 'pc15': labels_pc15})
#print(comparison.groupby('pc15')['pc2'].value_counts())

#print('Experiment 4: generated feature')
offers = ['emp_benefits', 'emp_discussed', 'emp_resources', 'emp_anonymity']
data['offers_index'] = (data[offers] == 'Yes').sum(axis=1)
#print(data['offers_index'].value_counts().sort_index())
X_with_index = X_scaled.copy()
X_with_index['offers_index'] = MinMaxScaler().fit_transform(data[['offers_index']])
labels_old = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_scaled)
labels_new = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X_with_index)
#print('Silhouette old, new:', round(silhouette_score(X_scaled, labels_old), 3),round(silhouette_score(X_with_index, labels_new), 3) )
comparison = pd.DataFrame({'old': labels_old, 'new': labels_new})
#print(comparison.groupby('old')['new'].value_counts())
print(X_with_index.corr()['offers_index'].sort_values(ascending=False).head(6).round(2))
