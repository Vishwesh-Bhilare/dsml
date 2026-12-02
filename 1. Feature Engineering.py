df = pd.read_csv("netflix.csv")

# Basic information
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Missing values
df["country"] = df["country"].fillna("Unknown")
df["rating"] = df["rating"].fillna(df["rating"].mode()[0])
df["release_year"] = df["release_year"].fillna(df["release_year"].median())

# Convert duration to number
df["duration"] = df["duration"].str.extract(r"(\d+)").astype(float)
df["duration"] = df["duration"].fillna(df["duration"].median())

# Encoding
df["type"] = LabelEncoder().fit_transform(df["type"])
df = pd.get_dummies(df, columns=["rating", "country"], dtype=int)

# Scaling
X = df.select_dtypes(include="number").drop(columns=["release_year"])
y = df["release_year"]

X = StandardScaler().fit_transform(X)

# Forward and Backward Selection
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression

model = LinearRegression()

f = SequentialFeatureSelector(model, n_features_to_select=2)
f.fit(X, y)
print("Forward:", f.get_support())

b = SequentialFeatureSelector(model, direction="backward", n_features_to_select=2)
b.fit(X, y)
print("Backward:", b.get_support())

# PCA
from sklearn.decomposition import PCA, KernelPCA

print("PCA:", PCA(n_components=2).fit_transform(X))

print("Kernel PCA:", KernelPCA(n_components=2).fit_transform(X))
