df = pd.read_csv("stock.csv")

X = df[["Open", "High", "Low", "Volume"]]
y = df["Close"]

X_train, X_test, y_train, y_test = train_test_split(X, y)

X_train = StandardScaler().fit_transform(X_train)
X_test = StandardScaler().fit_transform(X_test)

from sklearn.linear_model import LinearRegression, Ridge, Lasso

models = [LinearRegression(), Ridge(), Lasso()]

for model in models:
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print("\n", model)
    print("MAE:", mean_absolute_error(y_test, pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
    print("R2:", r2_score(y_test, pred))
    print("Train R2:", model.score(X_train, y_train))
