import pandas as pd

df = pd.read_csv("data/credit_risk_dataset.csv")
print("Shape:", df.shape)
print(df.head())
print("\nMissing values:\n", df.isnull().sum())