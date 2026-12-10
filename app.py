"""Tiny web UI.  Run with:  streamlit run app.py"""

import streamlit as st
from dotenv import load_dotenv

from extractor import extract
from resume import extract_resume, match_resume_to_job, score_resume

load_dotenv()
st.set_page_config(page_title="Job & Resume Extractor", page_icon="📄")
st.title("Job & Resume → JSON")

mode = st.radio("What do you want to do?", ["Job post", "Resume score", "Resume vs job"], horizontal=True)

if mode == "Job post":
    text = st.text_area("Paste a job post", height=300)
    if st.button("Extract", type="primary") and text.strip():
        with st.spinner("Extracting..."):
            result = extract(text)
        if result.suspicious_input:
            st.warning("This text contains possible prompt-injection phrases. They were ignored.")
        for w in result.warnings:
            st.info(w)
        st.json(result.model_dump())

else:
    resume_text = st.text_area("Paste a resume", height=300)
    job_text = st.text_area("Paste a job post", height=200) if mode == "Resume vs job" else ""

    if st.button("Analyze", type="primary") and resume_text.strip():
        with st.spinner("Reading resume..."):
            resume, warnings = extract_resume(resume_text)
        for w in warnings:
            st.warning(w)

        if resume:
            s = score_resume(resume)
            st.metric("Resume score", f"{s.score}/100", s.verdict)
            st.bar_chart(s.breakdown)
            if s.tips:
                st.subheader("How to improve")
                for tip in s.tips:
                    st.write(f"- {tip}")

            if job_text.strip():
                with st.spinner("Reading job post..."):
                    job = extract(job_text).data
                if job:
                    m = match_resume_to_job(resume, job)
                    st.subheader(f"Skill match: {m['match_percent']}%")
                    st.write("✅ Matched:", ", ".join(m["matched_skills"]) or "none")
                    st.write("❌ Missing:", ", ".join(m["missing_skills"]) or "none")

            with st.expander("Extracted resume JSON"):
                st.json(resume.model_dump())