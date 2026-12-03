
from pathlib import Path

import torch
import streamlit as st
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from src.keyword_analyzer import analyze_keywords


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "distilbert_spam"


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


def predict_sms(message):

    if not message or not message.strip():
        raise ValueError("Please enter a message.")

    # ==================================
    # 1. DISTILBERT PREDICTION
    # ==================================

    tokenizer, model = load_model()

    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=96
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(
            outputs.logits, dim=1
        )[0]

    ham_probability = probabilities[0].item()
    spam_probability = probabilities[1].item()

    # ==================================
    # 2. KEYWORD ANALYSIS
    # ==================================

    keyword_result = analyze_keywords(message)

    detected_keywords = keyword_result["detected_keywords"]
    keyword_count = keyword_result["keyword_count"]

    # ==================================
    # 3. HYBRID CLASSIFICATION
    # ==================================

    # Initial rule-based decision.
    # This threshold must be evaluated on validation data.

    if spam_probability >= 0.5 or keyword_count >= 2:
        final_label = "SPAM"

    else:
        final_label = "HAM"

    # ==================================
    # 4. RETURN RESULTS
    # ==================================

    return {
        "label": final_label,

        "confidence": (
            spam_probability
            if final_label == "SPAM"
            else ham_probability
        ),

        "ham_probability": ham_probability,
        "spam_probability": spam_probability,

        "detected_keywords": detected_keywords,
        "keyword_count": keyword_count,

        "distilbert_label": (
            "SPAM" if spam_probability >= ham_probability
            else "HAM"
        )
    }
