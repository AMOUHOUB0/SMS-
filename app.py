
import streamlit as st
import pandas as pd

from pathlib import Path


# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="SecureSMS",
    page_icon="🛡️",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "spam.csv"


# =====================================
# STYLE
# =====================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: bold;
    color: #2563EB;
}

.subtitle {
    font-size: 18px;
    color: #64748B;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# HEADER
# =====================================

st.markdown(
    '<p class="main-title">🛡️ SecureSMS</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Intelligent SMS Spam Detection Using Transfer Learning'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# =====================================
# PRESENTATION
# =====================================

st.header("Welcome to SecureSMS")

st.write("""
SecureSMS is an intelligent application designed to
detect unwanted SMS messages using Artificial Intelligence.

It uses Transfer Learning with DistilBERT to classify
messages into two categories:

- HAM: Normal message.
- SPAM: Unwanted or suspicious message.
""")

st.info(
    "Our objective is to help users identify potentially "
    "unwanted messages using Natural Language Processing."
)


# =====================================
# DATASET STATISTICS
# =====================================

st.header("Dataset Overview")

if DATA_PATH.exists():

    df = pd.read_csv(DATA_PATH)

    total = len(df)

    ham_count = (df["label"] == "ham").sum()
    spam_count = (df["label"] == "spam").sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Messages", f"{total:,}")
    col2.metric("Normal Messages", f"{ham_count:,}")
    col3.metric("Spam Messages", f"{spam_count:,}")

    st.subheader("Message Distribution")

    distribution = pd.DataFrame({
        "Category": ["HAM", "SPAM"],
        "Number of messages": [ham_count, spam_count]
    })

    st.bar_chart(
        distribution.set_index("Category")
    )

else:

    st.warning("Dataset not found. Please check data/spam.csv.")


# =====================================
# TECHNOLOGIES
# =====================================

st.divider()

st.header("Technologies Used")

col1, col2, col3 = st.columns(3)

col1.markdown("### 🐍 Python")
col1.write("Main programming language.")

col2.markdown("### 🤖 DistilBERT")
col2.write("Pre-trained NLP model.")

col3.markdown("### 🌐 Streamlit")
col3.write("Web application framework.")

st.divider()

st.caption(
    "SecureSMS | Transfer Learning Project | 2026"
)
