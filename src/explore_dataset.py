
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "spam.csv"

# Charger le dataset
df = pd.read_csv(DATA_FILE)

print("========== DATASET INFORMATION ==========")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate messages:")
print(df.duplicated().sum())

print("\nCategory distribution:")
print(df["label"].value_counts())

print("\nPercentage distribution:")
print(
    df["label"].value_counts(normalize=True) * 100
)

print("\nExample messages:")
for _, row in df.head(5).iterrows():
    print("\nLabel:", row["label"])
    print("Message:", row["message"])