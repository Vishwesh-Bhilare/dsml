df = pd.read_csv("stock.csv")

X = df[["Open", "High", "Low", "Volume"]]
y = df["Close"]

X = StandardScaler().fit_transform(X)

from sklearn.linear_model import LinearRegression, Ridge, Lasso

models = [LinearRegression(), Ridge(), Lasso()]

for model in models:
    scores = cross_val_score(model, X, y, cv=5)

    print("\n", model)
    print("CV Scores:", scores)
    print("Average:", scores.mean())

    model.fit(X, y)
    pred = model.predict(X)

    print("MAE:", mean_absolute_error(y, pred))
    print("RMSE:", np.sqrt(mean_squared_error(y, pred)))
    print("R2:", r2_score(y, pred))
