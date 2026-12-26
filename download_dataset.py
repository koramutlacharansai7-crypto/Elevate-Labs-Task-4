from sklearn.datasets import load_breast_cancer
import pandas as pd
import os

dataset = load_breast_cancer()

df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
df["target"] = dataset.target

os.makedirs("data", exist_ok=True)
df.to_csv("data/breast_cancer.csv", index=False)

print("Dataset saved successfully!")
print("Dataset shape:", df.shape)
print(df.head())