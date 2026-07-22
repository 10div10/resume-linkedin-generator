# AI Resume / LinkedIn Profile Generator

Agentic Text2Text pipeline built with **LangGraph + Groq (Llama 3.3 70B)**,
served via **FastAPI** with a **Streamlit** frontend.

## Architecture

```
Parser -> Writer -> JD-Matcher -> (Critic -> Writer)* -> Formatter
```

- **Parser**: raw text / old resume -> structured `{role, company, duration, bullets[]}`
- **Writer**: rewrites bullets into XYZ format (Accomplished X by doing Y, resulting in Z)
- **JD-Matcher**: scores draft bullets against target job description (keyword/skill overlap)
- **Critic**: if score < 0.7, gives specific revision feedback -> loops back to Writer (max 2 revisions)
- **Formatter**: final pass -> resume bullets or LinkedIn narrative, depending on mode

This mirrors the Planner -> Worker -> Critic loop pattern used in `langgraph-swe-agent`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
```

## Run

**API server:**
```bash
uvicorn app:app --reload
```
POST to `http://localhost:8000/api/generate`:
```json
{
  "raw_input": "Worked at X as ML intern. Built a RAG pipeline...",
  "target_jd": "Looking for ML engineer with RAG, NLP experience.",
  "mode": "resume"
}
```

**Streamlit UI:**
```bash
streamlit run streamlit_app.py
```

## Project structure

```
resume-generator/
├── app.py                # FastAPI server
├── streamlit_app.py       # Streamlit UI
├── models/
│   └── graph.py           # LangGraph pipeline (nodes + edges)
├── requirements.txt
├── .env.example
└── README.md
```

## Next steps / enhancements
- Add FAISS-retrieved few-shot examples of strong bullets to the Writer node (reuse BGE/FAISS RAG pattern)
- PDF export via `reportlab`
- Multiple resume format templates (ATS-friendly, modern, traditional)
- Swap in your own resume-ranking scorer for JD-Matcher instead of LLM-judged scoring
