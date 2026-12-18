import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spam Guard AI | Email Classifier",
    page_icon="🛡️",
    layout="wide",
)

MODEL_PATH = Path(__file__).resolve().parent / "spam_detection_model.pkl"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None, f"Model file not found at: {path}"
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, str(exc)


model, model_error = load_model(MODEL_PATH)

SAMPLES = {
    "None": ("", ""),
    "Spam Sample": (
        "URGENT: Claim your $1,000 reward",
        "Congratulations! You won a prize. Click http://bit.ly/claim-now and verify your account immediately.",
    ),
    "Ham Sample": (
        "Sprint review notes",
        "Hi team, attached are today's meeting notes and action items. Please share any feedback before tomorrow.",
    ),
}

# Sidebar
with st.sidebar:
    st.title("🛡️ Spam Guard AI")
    st.caption("Linear SVM Email & Message Classifier")
    st.divider()

    selected_sample = st.radio(
        "Quick test samples",
        list(SAMPLES.keys()),
        index=0,
    )
    if st.button("Apply sample", use_container_width=True):
        subj, body = SAMPLES[selected_sample]
        st.session_state["subject_input"] = subj
        st.session_state["body_input"] = body

    st.divider()
    st.markdown("**Model & Pipeline**")
    st.write("- **Estimator:** Linear SVM")
    st.write("- **Cleaning:** Lowercase, URL token, whitespace normalization")
    st.write("- **Status:** Ready" if model is not None else "- **Status:** Blocked / Unavailable")

# Header
st.title("🛡️ Spam Email Detection Dashboard")
st.write("Classify emails or messages as **Spam** or **Ham (Not Spam)** with a clean inference workflow.")

if model_error is not None:
    st.warning(
        "Model could not be loaded in this environment (often caused by OS Application Control / DLL policies locally). "
        "Deployment on Streamlit Cloud usually bypasses local Windows restrictions."
    )
    with st.expander("Technical error details"):
        st.code(model_error, language="text")

st.session_state.setdefault("subject_input", "")
st.session_state.setdefault("body_input", "")

tab_single, tab_batch, tab_about = st.tabs(["✉️ Single Email", "📂 Batch CSV", "ℹ️ Model Info"])

with tab_single:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.text_input("Subject (optional)", key="subject_input", placeholder="e.g., Account verification")
        st.text_area(
            "Email / Message Body",
            key="body_input",
            height=210,
            placeholder="Paste email text here...",
        )
        run_btn = st.button("Analyze Message", type="primary", use_container_width=True)

    with right:
        st.subheader("Prediction")
        if run_btn:
            body_val = st.session_state["body_input"].strip()
            subj_val = st.session_state["subject_input"].strip()
            if not body_val:
                st.info("Please enter a message first.")
            elif model is None:
                st.error("Cannot run prediction because the model is not loaded.")
            else:
                combined = f"{subj_val} {body_val}" if subj_val else body_val
                cleaned = clean_text(combined)
                pred = model.predict([cleaned])[0]
                label = str(pred).strip().lower()

                if label == "spam":
                    st.error("🚨 **SPAM** — High likelihood of unwanted or phishing content.")
                else:
                    st.success("✅ **HAM (Not Spam)** — Appears to be a legitimate message.")

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba([cleaned])[0]
                    st.metric("Confidence", f"{max(probs) * 100:.1f}%")
                elif hasattr(model, "decision_function"):
                    margin = float(model.decision_function([cleaned])[0])
                    st.metric("SVM Decision Margin", f"{margin:.3f}")

                with st.expander("Cleaned text sent to model"):
                    st.code(cleaned, language="text")
        else:
            st.caption("Click **Analyze Message** to see the classification result.")

with tab_batch:
    st.subheader("Batch CSV Classification")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        col_name = st.selectbox("Select text column", df.columns)
        if st.button("Run Batch Prediction", type="primary"):
            if model is None:
                st.error("Cannot run batch prediction because the model is not loaded.")
            else:
                cleaned_list = df[col_name].fillna("").map(clean_text).tolist()
                preds = model.predict(cleaned_list)
                out_df = df.copy()
                out_df["prediction"] = preds

                spam_cnt = int((pd.Series(preds).astype(str).str.lower() == "spam").sum())
                ham_cnt = len(out_df) - spam_cnt

                c1, c2, c3 = st.columns(3)
                c1.metric("Total", len(out_df))
                c2.metric("Spam", spam_cnt)
                c3.metric("Ham", ham_cnt)

                st.dataframe(out_df.head(50), use_container_width=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )

with tab_about:
    st.markdown(
        """
        - **Task:** Binary email classification (`spam` vs `ham`).
        - **Artifact:** `spam_detection_model.pkl` loaded with `joblib` and cached via `@st.cache_resource`.
        - **Deliverables:** Includes `app.py`, `requirements.txt`, notebook, `README.md`, and `CONTRIBUTIONS.md`.
        """
    )