df = pd.read_csv("online_learning.csv")

X = df.drop("Completed", axis=1)
y = df["Completed"]

X_train, X_test, y_train, y_test = train_test_split(X, y)

from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, BaggingClassifier

models = [
    BaggingClassifier(),
    AdaBoostClassifier(),
    GradientBoostingClassifier()
]

for model in models:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n", model)
    print("Accuracy:", accuracy_score(y_test, pred))
    print("F1:", f1_score(y_test, pred, average="weighted"))
