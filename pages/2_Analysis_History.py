
import streamlit as st
import pandas as pd


# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Analysis History | SecureSMS",
    page_icon="📊",
    layout="wide"
)


# =====================================
# HEADER
# =====================================

st.title("📊 Analysis History")

st.write(
    "View the messages analyzed during your current session."
)

st.divider()


# =====================================
# HISTORY
# =====================================

history = st.session_state.get("history", [])

if not history:

    st.info(
        "No analysis available yet. "
        "Go to Message Analyzer to analyze your first SMS."
    )

else:

    df = pd.DataFrame(history)

    total = len(df)
    spam_count = (df["label"] == "SPAM").sum()
    ham_count = (df["label"] == "HAM").sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Analyses", total)
    col2.metric("HAM Messages", ham_count)
    col3.metric("SPAM Messages", spam_count)

    st.divider()

    st.subheader("Analysis Records")

    display_df = df.rename(columns={
        "date": "Date",
        "message": "Message",
        "label": "Classification",
        "confidence": "Confidence"
    }).copy()

    display_df["Confidence"] = (
        display_df["Confidence"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    if st.button("🗑️ Clear History"):

        st.session_state.history = []

        st.rerun()
