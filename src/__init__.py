
from pathlib import Path

import torch
import streamlit as st

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# Chemin du modèle sauvegardé
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "distilbert_spam"


# Charger le modèle une seule fois
@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


# Analyser un SMS
def predict_sms(message):

    if not message or not message.strip():
        raise ValueError("Please enter a message.")

    tokenizer, model = load_model()

    # Tokenisation
    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=96
    )

    # Prédiction
    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_class = torch.argmax(
        probabilities
    ).item()

    confidence = probabilities[predicted_class].item()

    labels = {
        0: "HAM",
        1: "SPAM"
    }

    return {
        "label": labels[predicted_class],
        "confidence": confidence,
        "ham_probability": probabilities[0].item(),
        "spam_probability": probabilities[1].item()
    }
