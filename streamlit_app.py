import streamlit as st
from dotenv import load_dotenv

from models.graph import resume_graph
from models.pdf_utils import extract_text_from_pdf

load_dotenv()

st.set_page_config(page_title="Resume / LinkedIn Generator", page_icon="📄")
st.title("📄 AI Resume / LinkedIn Generator")
st.caption("LangGraph agent pipeline: Parser → Writer → JD-Matcher → Critic ⇄ Writer → Formatter")

mode = st.radio("Output type", ["resume", "linkedin"], horizontal=True)

input_method = st.radio("Input method", ["Paste text", "Upload PDF"], horizontal=True)

raw_input = ""

if input_method == "Upload PDF":
    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
    if uploaded_file is not None:
        try:
            raw_input = extract_text_from_pdf(uploaded_file.read())
            with st.expander("Extracted text (preview)"):
                st.text(raw_input[:2000] + ("..." if len(raw_input) > 2000 else ""))
        except ValueError as e:
            st.error(str(e))
else:
    raw_input = st.text_area(
        "Paste your raw experience / old resume text",
        height=200,
        placeholder="e.g. Worked at X as ML intern. Built a RAG pipeline and spam classifier...",
    )

target_jd = st.text_area(
    "Target job description (optional, improves keyword matching)",
    height=120,
)

if st.button("Generate", type="primary"):
    if not raw_input.strip():
        st.warning("Please enter your experience first.")
    else:
        with st.spinner("Running agent pipeline..."):
            result = resume_graph.invoke({
                "raw_input": raw_input,
                "target_jd": target_jd,
                "mode": mode,
            })

        st.subheader("Result")
        st.write(result["final_output"])

        col1, col2 = st.columns(2)
        with col1:
            score = result.get("jd_match_score")
            if score is not None:
                st.metric("JD match score", f"{score:.2f}")
        with col2:
            st.metric("Revisions", result.get("revision_count", 0))

        if result.get("critic_feedback"):
            with st.expander("Critic feedback (why it revised)"):
                st.write(result["critic_feedback"])
