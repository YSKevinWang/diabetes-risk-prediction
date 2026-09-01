import pandas as pd

df = pd.read_csv("data/diabetes.csv")

print("Missing values:")
print(df.isnull().sum())

print("\nZero counts:")
for col in df.columns:
    print(col, (df[col] == 0).sum())