df = pd.read_csv("stock.csv")

# Bar plot
sns.barplot(data=df, x="Company", y="Close")
plt.show()

# Pie chart
df.groupby("Company")["Volume"].sum().plot.pie(autopct="%1.1f%%")
plt.show()

# Histogram
df["Close"].hist()
plt.show()

# Heatmap
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True)
plt.show()

# Stock price trend
df["Date"] = pd.to_datetime(df["Date"])
df.groupby("Date")["Close"].mean().plot()
plt.show()
