
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_prepare_data(data_path):
    """
    Charge le dataset et prépare les données
    pour le modèle DistilBERT.
    """

    # Charger le dataset
    df = pd.read_csv(data_path)

    # Supprimer les valeurs manquantes
    df = df.dropna(subset=["label", "message"])

    # Nettoyer les espaces
    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    # Supprimer les messages vides
    df = df[df["message"] != ""]

    # Convertir les catégories en nombres
    df["label"] = df["label"].map({
        "ham": 0,
        "spam": 1
    })

    # Supprimer les éventuelles catégories inconnues
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Séparer les textes et les labels
    X = df["message"].tolist()
    y = df["label"].tolist()

    # Séparation 80% entraînement / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Data preparation completed!")
    print("Training messages:", len(X_train))
    print("Testing messages:", len(X_test))

    return X_train, X_test, y_train, y_test
