import pandas as pd

# Load dataset
df = pd.read_csv("synthetic_shg_data.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset shape (rows, columns):")
print(df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["recommended_buyer_type"].value_counts())