df = pd.read_csv("iris.csv")

X = df.drop("Species", axis=1)
y = LabelEncoder().fit_transform(df["Species"])

X_train, X_test, y_train, y_test = train_test_split(X, y)

X_train = StandardScaler().fit_transform(X_train)
X_test = StandardScaler().fit_transform(X_test)

from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, average="weighted"))
print("Recall:", recall_score(y_test, pred, average="weighted"))
print("F1:", f1_score(y_test, pred, average="weighted"))

# ROC and AUC
prob = model.predict_proba(X_test)

from sklearn.preprocessing import label_binarize

y_bin = label_binarize(y_test, classes=[0, 1, 2])

fpr, tpr, _ = roc_curve(y_bin.ravel(), prob.ravel())
print("AUC:", auc(fpr, tpr))

plt.plot(fpr, tpr)
plt.show()
