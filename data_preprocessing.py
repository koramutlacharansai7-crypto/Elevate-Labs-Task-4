import pandas as pd

df = pd.read_csv("data/breast_cancer.csv")

print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print("\nClass distribution:")
print(df["target"].value_counts())

df = df.drop_duplicates()
df = df.fillna(df.median())

df.to_csv("data/cleaned_breast_cancer.csv", index=False)

print("\nPreprocessing completed successfully!")