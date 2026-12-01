
import streamlit as st


st.set_page_config(
    page_title="About SecureSMS",
    page_icon="ℹ️",
    layout="wide"
)

st.title("ℹ️ About SecureSMS")

st.write(
    "SecureSMS is an academic project based on "
    "Transfer Learning and Natural Language Processing."
)

st.divider()

st.header("1. Project Objective")

st.write("""
The objective of SecureSMS is to classify SMS messages
into two categories:

- HAM: Normal messages.
- SPAM: Unwanted messages.

The application uses an Artificial Intelligence model
to analyze the textual content of SMS messages.
""")

st.header("2. Transfer Learning")

st.write("""
Transfer Learning is a Machine Learning technique
that reuses a model previously trained on a large dataset.

In this project, we use DistilBERT, a lightweight
Transformer model derived from BERT.

The model is fine-tuned on the SMS Spam Collection
dataset to perform binary text classification.
""")

st.header("3. Dataset")

st.write("""
Dataset: SMS Spam Collection

Source: UCI Machine Learning Repository

Number of messages: 5,574

Classes:
- HAM
- SPAM
""")

st.link_button(
    "Visit UCI Dataset",
    "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
)

st.header("4. Technologies")

technologies = {
    "Python": "Main programming language",
    "PyTorch": "Deep Learning framework",
    "Hugging Face": "Pre-trained Transformer models",
    "DistilBERT": "NLP classification model",
    "Streamlit": "Web application framework",
    "Scikit-learn": "Model evaluation"
}

for technology, description in technologies.items():

    st.markdown(
        f"**{technology}** – {description}"
    )

st.divider()

st.header("5. Project Limitations")

st.write("""
- The model is trained on a specific SMS dataset.
- It may not recognize every type of fraud.
- A HAM prediction does not guarantee that a message is safe.
- Model confidence is not necessarily a calibrated probability.
""")

st.caption(
    "SecureSMS | Academic Transfer Learning Project | 2026"
)
