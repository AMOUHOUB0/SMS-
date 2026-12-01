
import streamlit as st
from datetime import datetime

from src.predict import predict_sms



# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Message Analyzer | SecureSMS",
    page_icon="🔍",
    layout="wide"
)


# =====================================
# INITIALISATION DE L'HISTORIQUE
# =====================================

if "history" not in st.session_state:
    st.session_state.history = []


# =====================================
# HEADER
# =====================================

st.title("🔍 Message Analyzer")

st.write(
    "Enter an SMS message below to analyze "
    "whether it is normal or unwanted."
)

st.divider()


# =====================================
# MESSAGE INPUT
# =====================================

with st.form("sms_analysis_form"):

    message = st.text_area(
        "Enter your SMS message",
        placeholder=(
            "Example: Congratulations! "
            "You have won a free prize..."
        ),
        height=150
    )

    submitted = st.form_submit_button(
        "🔎 Analyze Message",
        use_container_width=True
    )


# =====================================
# ANALYSIS
# =====================================

if submitted:

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        try:

            with st.spinner(
                "DistilBERT is analyzing your message..."
            ):

                result = predict_sms(message)

            label = result["label"]
            confidence = result["confidence"]

            # Save result in session history
            st.session_state.history.append({
                "date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "message": message,
                "label": label,
                "confidence": confidence
            })

            st.divider()

            st.subheader("Analysis Result")

            if label == "SPAM":

                st.error(
                    "🚨 SPAM DETECTED! "
                    "This message may be unwanted or suspicious."
                )

            else:

                st.success(
                    "✅ HAM DETECTED! "
                    "The model classifies this message as normal."
                )

            # Confidence
            st.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.progress(confidence)

            # Probabilities
            st.subheader("Prediction Probabilities")

            col1, col2 = st.columns(2)

            col1.metric(
                "HAM",
                f"{result['ham_probability'] * 100:.2f}%"
            )

            col2.metric(
                "SPAM",
                f"{result['spam_probability'] * 100:.2f}%"
            )

            if confidence < 0.70:

                st.warning(
                    "The model has relatively low confidence. "
                    "Please review this message carefully."
                )

            st.caption(
                "This prediction is an automated classification, "
                "not a guarantee of message safety."
            )

        except Exception as error:

            st.error(f"Analysis failed: {error}")
