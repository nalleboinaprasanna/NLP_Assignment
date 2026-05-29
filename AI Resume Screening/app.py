"""
app.py  — AI Resume Screening System (Streamlit UI)
=====================================================
This is the main file you run to start the application.
Run it with:  streamlit run app.py

The original project was command-line only (just print statements).
This version adds a nice Streamlit web UI so you can actually
interact with it in a browser — much more student-friendly!

Pipeline:  Resume → Skill Extraction → Matching → Scoring → Explanation
"""

import streamlit as st
import json

# Import our helper functions from the other file
from resume_helper import run_screening


# ─── Page Configuration ──────────────────────────────────────────────────────
# This sets the browser tab title and layout
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="centered"
)

# ─── Custom CSS for a cleaner look ───────────────────────────────────────────
# We inject some CSS to make the app look nicer than default Streamlit
st.markdown("""
<style>
    /* Main heading style */
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        color: #1a1a2e;
    }
    .sub-title {
        text-align: center;
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }

    /* Score display — big centered number */
    .score-box {
        text-align: center;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .score-high   { background: #d4edda; color: #155724; }
    .score-medium { background: #fff3cd; color: #856404; }
    .score-low    { background: #f8d7da; color: #721c24; }

    .score-number {
        font-size: 3rem;
        font-weight: 800;
    }
    .score-label {
        font-size: 0.9rem;
        margin-top: 0.3rem;
    }

    /* Result cards */
    .result-card {
        background: #f8f9fa;
        border-left: 4px solid #4361ee;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.8rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">📄 AI Resume Screening System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Paste a resume and job description — the AI will evaluate the candidate</div>', unsafe_allow_html=True)

st.divider()


# ─── Input Section ───────────────────────────────────────────────────────────
# We use two columns so the inputs sit side-by-side
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("#### 📝 Job Description")
    job_desc = st.text_area(
        "What are you hiring for?",
        value="Looking for Data Scientist with Python, ML, DL, SQL, Data Visualization",
        height=180,
        label_visibility="collapsed"
    )

with col_right:
    st.markdown("#### 📋 Candidate Resume")
    resume_text = st.text_area(
        "Paste resume here",
        value="3 years Data Scientist\nSkills: Python, Machine Learning, Deep Learning, SQL, TensorFlow",
        height=180,
        label_visibility="collapsed"
    )


# ─── Pre-built sample resumes (for quick testing) ────────────────────────────
# Students can click these to quickly test different scenarios
st.markdown("##### 🧪 Quick Test Samples")
sample_col1, sample_col2, sample_col3 = st.columns(3)

with sample_col1:
    if st.button("🟢 Strong Resume", use_container_width=True):
        st.session_state["resume"] = (
            "3 years Data Scientist\n"
            "Skills: Python, Machine Learning, Deep Learning, SQL, TensorFlow"
        )
        st.rerun()

with sample_col2:
    if st.button("🟡 Average Resume", use_container_width=True):
        st.session_state["resume"] = (
            "1 year Data Analyst\n"
            "Skills: Python, SQL, Excel"
        )
        st.rerun()

with sample_col3:
    if st.button("🔴 Weak Resume", use_container_width=True):
        st.session_state["resume"] = (
            "Fresher\n"
            "Skills: Communication, MS Word"
        )
        st.rerun()

# If a sample button was clicked, update the resume text area
if "resume" in st.session_state:
    resume_text = st.session_state["resume"]
    del st.session_state["resume"]

st.divider()


# ─── Run Pipeline Button ─────────────────────────────────────────────────────
if st.button("🚀 Screen This Resume", type="primary", use_container_width=True):

    # Check that both fields have content
    if not job_desc.strip() or not resume_text.strip():
        st.warning("⚠️ Please fill in both the job description and the resume.")
    else:
        # Show a spinner while the AI is working
        with st.spinner("🔍 Analyzing resume... this may take a few seconds..."):
            results = run_screening(resume_text, job_desc)

        # ── Display Results ──────────────────────────────────────────────

        st.markdown("## 📊 Screening Results")

        # -- Score Display --
        score = results["score"]
        if score >= 70:
            css_class = "score-high"
            emoji = "✅"
        elif score >= 40:
            css_class = "score-medium"
            emoji = "⚠️"
        else:
            css_class = "score-low"
            emoji = "❌"

        st.markdown(f"""
        <div class="score-box {css_class}">
            <div class="score-number">{emoji} {score}%</div>
            <div class="score-label">Match Score</div>
        </div>
        """, unsafe_allow_html=True)

        # -- Extracted Info --
        with st.expander("🔎 Step 1 — Extracted Information", expanded=True):
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            try:
                extracted_data = json.loads(results["extracted"])
                st.json(extracted_data)
            except json.JSONDecodeError:
                st.code(results["extracted"])
            st.markdown('</div>', unsafe_allow_html=True)

        # -- Match Details --
        with st.expander("🎯 Step 2 — Skill Matching", expanded=True):
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            try:
                match_data = json.loads(results["matched"])
                # Show matching and missing skills nicely
                if "matching_skills" in match_data:
                    st.markdown("**✅ Matching Skills:** " + ", ".join(match_data["matching_skills"]))
                if "missing_skills" in match_data:
                    st.markdown("**❌ Missing Skills:** " + ", ".join(match_data["missing_skills"]))
                st.markdown(f"**📈 Match Percentage:** {match_data.get('match_percentage', 'N/A')}%")
            except json.JSONDecodeError:
                st.code(results["matched"])
            st.markdown('</div>', unsafe_allow_html=True)

        # -- Explanation --
        with st.expander("💬 Step 4 — AI Explanation", expanded=True):
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.write(results["explanation"])
            st.markdown('</div>', unsafe_allow_html=True)


# ─── Footer ──────────────────────────────────────────────────────────────────
st.divider()
st.caption("🎓 NLP Assignment 6 — AI Resume Screening System | Built with Streamlit + Groq LLaMA")
