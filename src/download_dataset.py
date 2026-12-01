
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from io import StringIO

import requests
import pandas as pd

# URL officielle du dataset UCI
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

# Chemin du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = DATA_DIR / "spam.csv"

print("Downloading SMS Spam Collection...")

response = requests.get(URL, timeout=60)
response.raise_for_status()

# Ouvrir le fichier ZIP en mémoire
with ZipFile(BytesIO(response.content)) as archive:

    # Trouver le fichier contenant les SMS
    filename = next(
        name for name in archive.namelist()
        if name.endswith("SMSSpamCollection")
    )

    content = archive.read(filename).decode("utf-8")

# Lire les données
df = pd.read_csv(
    StringIO(content),
    sep="\t",
    header=None,
    names=["label", "message"],
    on_bad_lines="warn"
)

# Vérifier les données
df = df.dropna(subset=["label", "message"])

# Sauvegarder au format CSV
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

print("\nDataset downloaded successfully!")
print("Number of messages:", len(df))
print("\nCategory distribution:")
print(df["label"].value_counts())

print("\nFirst 5 messages:")
print(df.head())

print("\nSaved at:", OUTPUT_FILE)