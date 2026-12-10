"""Tiny web UI.  Run with:  streamlit run app.py"""

import streamlit as st
from dotenv import load_dotenv

from extractor import extract

load_dotenv()
st.set_page_config(page_title="Job Post Extractor", page_icon="📄")
st.title("Job Post → JSON")
st.caption("Paste a job post copied from LinkedIn, Naukri, Indeed, anywhere.")

text = st.text_area("Job post", height=300)

if st.button("Extract", type="primary") and text.strip():
    with st.spinner("Extracting..."):
        result = extract(text)
    if result.suspicious_input:
        st.warning("This text contains possible prompt-injection phrases. They were ignored.")
    for w in result.warnings:
        st.info(w)
    st.json(result.model_dump())