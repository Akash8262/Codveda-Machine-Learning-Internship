import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# ============================
# Load Dataset
# ============================

df = pd.read_csv(
    "dataset/house Prediction Data Set.csv",
    sep=r"\s+",
    header=None,
    engine="python"
)

# Column Names
df.columns = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "B",
    "LSTAT",
    "MEDV"
]

print("=" * 50)
print("First 5 Rows")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

# ============================
# Handle Missing Values
# ============================

imputer = SimpleImputer(strategy="median")

df[:] = imputer.fit_transform(df)

# ============================
# Features & Target
# ============================

X = df.drop("MEDV", axis=1)
y = df["MEDV"]

# ============================
# Standardize Features
# ============================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ============================
# Train Test Split
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42
)

# ============================
# Results
# ============================

print("\nFeature Matrix Shape:", X_scaled.shape)

print("\nTraining Set")
print(X_train.shape)

print("\nTesting Set")
print(X_test.shape)

print("\nTarget Training Shape")
print(y_train.shape)

print("\nTarget Testing Shape")
print(y_test.shape)

print("\nData Preprocessing Completed Successfully!")