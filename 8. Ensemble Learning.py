df = pd.read_csv("online_learning.csv")

X = df.drop("Completed", axis=1)
y = df["Completed"]

X_train, X_test, y_train, y_test = train_test_split(X, y)

from sklearn.ensemble import BaggingClassifier

model = BaggingClassifier(n_estimators=10)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))
