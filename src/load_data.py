import pandas as pd

df = pd.read_csv("data/diabetes.csv")

print(df.head())
print(df.info())
print(df.describe())