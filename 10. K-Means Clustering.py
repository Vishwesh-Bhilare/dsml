df = pd.read_csv("cricket.csv")

X = df[["Runs", "Wickets", "Strike_Rate", "Economy"]]

X = StandardScaler().fit_transform(X)

from sklearn.cluster import KMeans

model = KMeans(n_clusters=3)
labels = model.fit_predict(X)

df["Cluster"] = labels

print(df[["Runs", "Wickets", "Cluster"]])
print("Silhouette Score:", silhouette_score(X, labels))

plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.show()
