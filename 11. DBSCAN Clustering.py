df = pd.read_csv("cricket.csv")

X = df[["Runs", "Wickets", "Strike_Rate", "Economy"]]

X = StandardScaler().fit_transform(X)

from sklearn.cluster import DBSCAN

model = DBSCAN()
labels = model.fit_predict(X)

df["Cluster"] = labels

print(df[["Runs", "Wickets", "Cluster"]])

# Silhouette Score
if len(set(labels) - {-1}) > 1:
    print("Silhouette Score:", silhouette_score(X, labels))
else:
    print("Not enough clusters")

plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.show()
