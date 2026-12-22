"""Streamlit demo for the AI-Powered Software Requirements Analyzer.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline import RequirementAnalyzer

st.set_page_config(page_title="Requirements Analyzer", page_icon="📋", layout="wide")

SAMPLE_PATH = Path("data/sample_srs.txt")
SAMPLE = SAMPLE_PATH.read_text(encoding="utf-8") if SAMPLE_PATH.exists() else ""


@st.cache_resource(show_spinner="Loading models...")
def get_analyzer(classifier: str) -> RequirementAnalyzer:
    return RequirementAnalyzer(classifier=classifier)


st.title("AI-Powered Software Requirements Analyzer")
st.caption(
    "Paste an SRS or upload a .txt file. Each requirement is classified "
    "(Functional / NFR type), checked for ambiguity, and parsed for actor and action."
)

# ---- sidebar -------------------------------------------------------------
available = RequirementAnalyzer.available_classifiers()
with st.sidebar:
    st.header("Settings")
    if not available:
        st.error("No trained model found. Run: python train_final.py --data data/promise_nfr.csv")
        st.stop()
    names = {"svm": "TF-IDF + LinearSVM (default)", "bert": "DistilBERT"}
    classifier = st.radio("Classifier", available, format_func=lambda k: names.get(k, k))
    if "bert" not in available:
        st.caption("DistilBERT not found in models/distilbert_type (see README).")
    st.markdown("---")
    st.caption("Ambiguity detection is rule-based; it is precise but misses semantic ambiguity (recall ~0.37 on held-out data).")

# ---- input ---------------------------------------------------------------
if "text" not in st.session_state:
    st.session_state["text"] = ""

col_a, col_b = st.columns([1, 1])
with col_a:
    if st.button("Load sample SRS", disabled=not SAMPLE):
        st.session_state["text"] = SAMPLE
with col_b:
    up = st.file_uploader("or upload .txt", type=["txt"], label_visibility="collapsed")
    if up is not None and st.session_state.get("_loaded_file") != (up.name, up.size):
        st.session_state["text"] = up.read().decode("utf-8", errors="ignore")
        st.session_state["_loaded_file"] = (up.name, up.size)

text = st.text_area("SRS text (one requirement per line, bullets/numbers are fine)",
                    key="text", height=240)

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("Please paste some requirements first.")
    else:
        try:
            st.session_state["df"] = get_analyzer(classifier).analyze(text)
        except Exception as e:  # model missing, etc.
            st.session_state["df"] = None
            st.error(f"Could not analyze: {e}")

df = st.session_state.get("df")
if df is not None:
    if df.empty:
        st.warning("No requirements found (lines under 4 words are skipped).")
    else:
        s = RequirementAnalyzer.summary(df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Requirements", s["requirements"])
        m2.metric("Functional", s["functional"])
        m3.metric("Non-functional", s["non_functional"])
        m4.metric("Ambiguous", f"{s['ambiguous']} ({s['ambiguous_pct']:.0f}%)")

        left, right = st.columns(2)
        with left:
            st.subheader("Requirement types")
            st.bar_chart(pd.Series(s["by_type"]))
        with right:
            st.subheader("Most common ambiguity flags")
            if s["top_flags"]:
                st.bar_chart(pd.Series(s["top_flags"]))
            else:
                st.write("No ambiguity flags.")

        st.subheader("Results")
        only_amb = st.checkbox("Show only ambiguous requirements", value=False)
        view = df[df["is_ambiguous"]] if only_amb else df
        st.dataframe(view, use_container_width=True, hide_index=True)

        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="requirements_report.csv", mime="text/csv")
