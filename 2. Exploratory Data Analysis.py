df = pd.read_csv("creditcard.csv")

# Basic information
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Correlation
sns.heatmap(df.corr(numeric_only=True))
plt.show()

# Histogram
df["Amount"].hist()
plt.show()

# Scatter plot
plt.scatter(df["Time"], df["Amount"])
plt.show()

# Box plot
sns.boxplot(x=df["Amount"])
plt.show()
