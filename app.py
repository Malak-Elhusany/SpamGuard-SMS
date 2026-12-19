import gzip
import io
import pickle
import zipfile
from pathlib import Path
from typing import Any, Optional, Tuple

import streamlit as st

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SpamGuard-SMS | Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f2942 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        color: #f8fafc;
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7dd3fc;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 10px;
        letter-spacing: 0.02em;
    }
    .hero-title {
        font-size: 28px;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 14.5px;
        margin: 0;
    }

    .result-card {
        border-radius: 14px;
        padding: 22px;
        border: 1px solid;
        margin-bottom: 14px;
    }
    .result-spam {
        background: rgba(239, 68, 68, 0.10);
        border-color: rgba(239, 68, 68, 0.45);
    }
    .result-ham {
        background: rgba(16, 185, 129, 0.10);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .result-label-spam {
        color: #f87171;
        font-size: 22px;
        font-weight: 700;
        margin: 0 0 6px 0;
    }
    .result-label-ham {
        color: #34d399;
        font-size: 22px;
        font-weight: 700;
        margin: 0 0 6px 0;
    }
    .result-desc {
        color: #cbd5e1;
        font-size: 13.5px;
        margin: 0;
        line-height: 1.5;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 10px;
    }
    .chip {
        font-size: 12px;
        padding: 4px 10px;
        border-radius: 8px;
        background: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.22);
        color: #e2e8f0;
    }

    .panel {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 18px 20px;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7, #0ea5e9);
        color: #ffffff;
        border: none;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.08);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sample SMS Messages
# ---------------------------------------------------------------------------
SAMPLES = {
    "None": "",
    "Spam — Prize / OTP Scam": (
        "URGENT! You won a $1,000 Walmart gift card. Claim now at "
        "http://bit.ly/claim-prize or reply STOP to opt out."
    ),
    "Spam — Bank Alert Bait": (
        "Security Alert: Your account is temporarily locked. Verify your "
        "PIN immediately at https://secure-verify-sms.example/login"
    ),
    "Ham — Daily Check-in": (
        "Hey! Are we still meeting at the library around 2 PM to review "
        "the graduation project slides?"
    ),
    "Ham — Delivery Update": (
        "Your package from Cairo Hub is out for delivery today between "
        "3 PM and 5 PM. No reply needed."
    ),
}

# ---------------------------------------------------------------------------
# Model Loading & Diagnostics
# ---------------------------------------------------------------------------
MODEL_CANDIDATES = [
    "spam_detection_model.pkl",
    "sms_spam_model.pkl",
    "model.pkl",
    "spam_detection_model.joblib",
]


def _inspect_file_header(path: Path) -> Tuple[str, bytes]:
    data = path.read_bytes()
    if data.startswith(b"<!DOCTYPE") or data.startswith(b"<html") or b"<head>" in data[:256].lower():
        return "html", data
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return "git_lfs_pointer", data
    if zipfile.is_zipfile(io.BytesIO(data)):
        return "zip_joblib", data
    if data.startswith(b"\x1f\x8b"):
        return "gzip", data
    return "binary", data


def _unwrap_model(obj: Any) -> Tuple[Any, Optional[Any]]:
    if isinstance(obj, dict):
        model = (
            obj.get("model")
            or obj.get("estimator")
            or obj.get("classifier")
            or obj.get("pipeline")
        )
        vectorizer = (
            obj.get("vectorizer")
            or obj.get("tfidf")
            or obj.get("tfidf_vectorizer")
            or obj.get("count_vectorizer")
        )
        return model, vectorizer
    if isinstance(obj, (tuple, list)) and len(obj) == 2:
        first, second = obj
        if hasattr(first, "transform") and hasattr(second, "predict"):
            return second, first
        if hasattr(first, "predict") and hasattr(second, "transform"):
            return first, second
    return obj, None


def _try_load_bytes(data: bytes) -> Tuple[Optional[Any], list[str]]:
    errors = []

    try:
        return pickle.loads(data), errors
    except Exception as e:
        errors.append(f"pickle: {e}")

    try:
        import joblib

        return joblib.load(io.BytesIO(data)), errors
    except Exception as e:
        errors.append(f"joblib: {e}")

    if data.startswith(b"\x1f\x8b"):
        try:
            decompressed = gzip.decompress(data)
            try:
                return pickle.loads(decompressed), errors
            except Exception as e:
                errors.append(f"gzip+pickle: {e}")
            try:
                import joblib

                return joblib.load(io.BytesIO(decompressed)), errors
            except Exception as e:
                errors.append(f"gzip+joblib: {e}")
        except Exception as e:
            errors.append(f"gzip: {e}")

    return None, errors


@st.cache_resource(show_spinner="Loading Linear SVM SMS model...")
def load_model_bundle() -> Tuple[Optional[Any], Optional[Any], Optional[str], dict]:
    diagnostics: dict = {
        "found_file": None,
        "kind": None,
        "size_bytes": None,
        "loader_used": None,
        "classes": None,
    }

    for name in MODEL_CANDIDATES:
        path = Path(name)
        if not path.exists():
            continue

        kind, data = _inspect_file_header(path)
        diagnostics.update({"found_file": name, "kind": kind, "size_bytes": len(data)})

        if len(data) == 0:
            return None, None, f"'{name}' is empty (0 bytes). Re-upload the model file.", diagnostics
        if kind == "git_lfs_pointer":
            return (
                None,
                None,
                f"'{name}' is a Git LFS pointer text file, not the actual binary model.",
                diagnostics,
            )
        if kind == "html":
            return (
                None,
                None,
                f"'{name}' contains HTML instead of a serialized model.",
                diagnostics,
            )

        raw, errs = _try_load_bytes(data)
        if raw is None:
            return (
                None,
                None,
                f"Failed to load '{name}' ({kind}, {len(data)} bytes). Details: {' | '.join(errs)}",
                diagnostics,
            )

        model, vectorizer = _unwrap_model(raw)
        if model is None or not hasattr(model, "predict"):
            return (
                None,
                None,
                f"'{name}' loaded (type: {type(raw).__name__}), but no valid predictor with .predict() was found.",
                diagnostics,
            )

        diagnostics["loader_used"] = type(raw).__name__
        if hasattr(model, "classes_"):
            diagnostics["classes"] = [str(c) for c in getattr(model, "classes_")]
        return model, vectorizer, None, diagnostics

    return (
        None,
        None,
        "Model file not found in repository root (expected spam_detection_model.pkl).",
        diagnostics,
    )


def _prepare_input(text: str, vectorizer: Optional[Any]) -> Any:
    if vectorizer is not None:
        return vectorizer.transform([text])
    return [text]


def _normalize_label(pred: Any, invert: bool = False) -> Tuple[bool, str]:
    if isinstance(pred, (int, float)):
        is_spam = int(pred) == 1
    else:
        s = str(pred).strip().lower()
        if s in {"ham", "legitimate", "not_spam", "not spam"}:
            is_spam = False
        elif s in {"spam", "1", "true", "junk", "malicious"}:
            is_spam = True
        else:
            is_spam = False

    if invert:
        is_spam = not is_spam
    return is_spam, ("SPAM" if is_spam else "HAM (Legitimate)")


def predict_sms(
    text: str,
    model: Any,
    vectorizer: Optional[Any],
    invert: bool = False,
) -> Tuple[bool, str, Optional[float], str, Any]:
    features = _prepare_input(text, vectorizer)
    raw_pred = model.predict(features)[0]
    is_spam, label = _normalize_label(raw_pred, invert=invert)

    score: Optional[float] = None
    metric_kind = "Model Output"
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(features)[0]
            score = float(max(probs))
            metric_kind = "Confidence"
        except Exception:
            pass
    if score is None and hasattr(model, "decision_function"):
        try:
            margin = float(model.decision_function(features)[0])
            score = -margin if invert else margin
            metric_kind = "SVM Margin"
        except Exception:
            pass

    return is_spam, label, score, metric_kind, raw_pred


def extract_signals(text: str) -> list[str]:
    lower = text.lower()
    signals = []
    if any(tok in lower for tok in ["http://", "https://", "www.", "bit.ly"]):
        signals.append("Contains URL / Shortlink")
    if any(
        k in lower
        for k in ["free", "win", "won", "prize", "claim", "urgent", "verify", "otp", "pin", "gift"]
    ):
        signals.append("Promotional / Urgency Keywords")
    if any(ch.isdigit() for ch in text) and len(text) < 180:
        signals.append("Numeric / Code Pattern")
    if text.count("!") >= 2 or (len(text) > 12 and sum(c.isupper() for c in text) / len(text) > 0.35):
        signals.append("Emphasis / ALL-CAPS")
    return signals or ["Standard Text Structure"]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ SpamGuard-SMS")
    st.caption("SMS Spam Intelligence • Linear SVM")
    st.divider()

    selected_sample = st.radio("Quick SMS Test Samples", list(SAMPLES.keys()), index=0)
    if st.button("Load Sample into Editor", use_container_width=True):
        st.session_state["sms_input"] = SAMPLES[selected_sample]

    st.divider()
    st.markdown("**Calibration**")
    # Default True because your Linear SVM produced negative margin (-0.197) on phishing SMS
    invert_polarity = st.checkbox(
        "Invert prediction polarity (0 ↔ 1)",
        value=True,
        help="Enable if the trained estimator encodes HAM as 1 and SPAM as 0.",
    )

    st.divider()
    st.markdown("**Pipeline Architecture**")
    st.markdown(
        "- **Classifier:** Linear SVM\n"
        "- **Domain:** SMS Text Messages\n"
        "- **Runtime:** Cloud Inference\n"
        "- **Modes:** Single SMS & Batch CSV"
    )

model, vectorizer, load_err, diag = load_model_bundle()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">● SMS CLASSIFICATION ENGINE</div>
        <div class="hero-title">SpamGuard-SMS Dashboard</div>
        <p class="hero-sub">
            Real-time SMS spam detection powered by a Linear SVM pipeline — built for single-message triage,
            CSV batch audits, and transparent model inspection.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Target Channel", "SMS")
k2.metric("Estimator", "Linear SVM")
k3.metric("Vectorizer", "Embedded / Pipeline" if vectorizer is None else "TF-IDF")
k4.metric("System Status", "Online" if not load_err else "Model Error")

st.markdown("")

if load_err:
    st.error(f"Model initialization issue: {load_err}")
    with st.expander("Artifact Diagnostics & Fix Guide"):
        st.json(diag)
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_single, tab_batch, tab_model = st.tabs(
    ["💬 Single SMS Scanner", "📁 Batch CSV Audit", "🧠 Model & Architecture"]
)

# --- Tab 1: Single SMS ---
with tab_single:
    col_input, col_result = st.columns([1.25, 1], gap="large")

    with col_input:
        st.markdown("#### Compose / Paste SMS")
        default_text = st.session_state.get("sms_input", "")
        sms_text = st.text_area(
            "SMS Message Content",
            value=default_text,
            height=190,
            placeholder="Paste an incoming SMS message here (e.g., bank alerts, promo links, personal texts)...",
            label_visibility="collapsed",
        )
        st.session_state["sms_input"] = sms_text

        meta_col1, meta_col2 = st.columns(2)
        meta_col1.caption(f"Characters: {len(sms_text)}")
        meta_col2.caption(f"Words: {len(sms_text.split()) if sms_text.strip() else 0}")

        btn_col1, btn_col2 = st.columns([2, 1])
        analyze_clicked = btn_col1.button("Analyze SMS", type="primary", use_container_width=True)
        if btn_col2.button("Clear", use_container_width=True):
            st.session_state["sms_input"] = ""
            st.rerun()

    with col_result:
        st.markdown("#### Classification Verdict")
        if analyze_clicked:
            cleaned = sms_text.strip()
            if not cleaned:
                st.warning("Please enter or select an SMS message before running classification.")
            else:
                try:
                    is_spam, label, score, metric_kind, raw_pred = predict_sms(
                        cleaned, model, vectorizer, invert=invert_polarity
                    )
                    card_cls = "result-spam" if is_spam else "result-ham"
                    label_cls = "result-label-spam" if is_spam else "result-label-ham"
                    verdict_note = (
                        "High likelihood of unsolicited promotional, phishing, or deceptive SMS content."
                        if is_spam
                        else "Message aligns with normal conversational or transactional SMS patterns."
                    )
                    st.markdown(
                        f"""
                        <div class="result-card {card_cls}">
                            <div class="{label_cls}">{"🚨 " if is_spam else "✅ "}{label}</div>
                            <p class="result-desc">{verdict_note}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if score is not None:
                        if metric_kind == "Confidence":
                            st.progress(min(max(score, 0.0), 1.0), text=f"Model Confidence: {score:.1%}")
                        else:
                            st.metric("Linear SVM Decision Margin", f"{score:+.3f}")
                            st.caption(f"Raw estimator output: `{raw_pred}` • Polarity inverted: `{invert_polarity}`")

                    signals = extract_signals(cleaned)
                    chips_html = "".join(f'<span class="chip">{s}</span>' for s in signals)
                    st.markdown("**Heuristic Signals Detected**")
                    st.markdown(f'<div class="chip-row">{chips_html}</div>', unsafe_allow_html=True)

                except Exception as exc:
                    st.error(f"Inference failed: {exc}")
        else:
            st.markdown(
                """
                <div class="panel">
                    <p style="color:#94a3b8; margin:0; font-size:14px;">
                        Enter an SMS on the left and click <strong>Analyze SMS</strong> to inspect the verdict,
                        decision margin, and surface risk signals.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# --- Tab 2: Batch CSV ---
with tab_batch:
    st.markdown("#### Batch SMS Classification")
    st.caption("Upload a CSV file containing SMS messages. You can pick which column holds the text.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            import pandas as pd
        except ImportError as exc:
            st.error(f"pandas is unavailable in this environment: {exc}")
            st.stop()

        df = pd.read_csv(uploaded)
        if df.empty:
            st.warning("The uploaded CSV file is empty.")
        else:
            text_col = st.selectbox("Select SMS text column", options=list(df.columns))
            if st.button("Run Batch Classification", type="primary"):
                messages = df[text_col].fillna("").astype(str).tolist()
                preds, margins = [], []

                with st.spinner(f"Classifying {len(messages)} SMS messages..."):
                    for msg in messages:
                        if not msg.strip():
                            preds.append("EMPTY")
                            margins.append(None)
                            continue
                        is_spam, _, score, _, _ = predict_sms(
                            msg, model, vectorizer, invert=invert_polarity
                        )
                        preds.append("SPAM" if is_spam else "HAM")
                        margins.append(round(score, 4) if score is not None else None)

                out_df = df.copy()
                out_df["prediction"] = preds
                if any(m is not None for m in margins):
                    out_df["score_or_margin"] = margins

                spam_count = sum(1 for p in preds if p == "SPAM")
                ham_count = sum(1 for p in preds if p == "HAM")
                total_valid = max(spam_count + ham_count, 1)

                m1, m2, m3 = st.columns(3)
                m1.metric("Total SMS", len(out_df))
                m2.metric("Spam Detected", spam_count, f"{spam_count / total_valid:.1%}")
                m3.metric("Legitimate (Ham)", ham_count, f"{ham_count / total_valid:.1%}")

                st.dataframe(out_df, use_container_width=True, height=340)

                csv_buf = io.StringIO()
                out_df.to_csv(csv_buf, index=False)
                st.download_button(
                    "Download Classified CSV",
                    data=csv_buf.getvalue(),
                    file_name="spamguard_sms_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

# --- Tab 3: Model Info ---
with tab_model:
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Model Notes")
        st.markdown(
            """
            - **Task:** Binary SMS classification (`HAM` vs. `SPAM`).
            - **Algorithm:** Linear Support Vector Machine (Linear SVM) for high-dimensional text features.
            - **Polarity Control:** Supports inverting class polarity in the sidebar when the serialized estimator uses inverted numeric labels.
            """
        )
    with right:
        st.markdown("#### Loaded Artifact Info")
        st.json(diag)