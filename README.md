<div align="center">

# 📄 AI Resume / LinkedIn Profile Generator

**Agentic Text2Text pipeline that rewrites your experience into JD-matched, XYZ-format bullets**

[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logo=lightning&logoColor=white)](https://console.groq.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Llama 3.3 70B](https://img.shields.io/badge/Llama%203.3%2070B-0467DF?style=for-the-badge&logo=meta&logoColor=white)](https://console.groq.com)

[![Status](https://img.shields.io/badge/status-active-2ECC71?style=flat-square)](#)
[![License](https://img.shields.io/badge/license-MIT-9B59B6?style=flat-square)](./LICENSE)

</div>

Built with **LangGraph + Groq (Llama 3.3 70B)**, served via **FastAPI** with a **Streamlit** frontend.

---

## 🧭 Architecture

```
📝 Parser → ✍️ Writer → 🎯 JD-Matcher → (🧐 Critic → ✍️ Writer)* → 🎨 Formatter
```

| Node | Role |
|---|---|
| 📝 **Parser** | Raw text / old resume → structured `{role, company, duration, bullets[]}` |
| ✍️ **Writer** | Rewrites bullets into XYZ format *(Accomplished X by doing Y, resulting in Z)* |
| 🎯 **JD-Matcher** | Scores draft bullets against target job description (keyword/skill overlap) |
| 🧐 **Critic** | If score < 0.7, gives specific revision feedback → loops back to Writer (max 2 revisions) |
| 🎨 **Formatter** | Final pass → resume bullets or LinkedIn narrative, depending on mode |

This mirrors the Planner → Worker → Critic loop pattern used in `langgraph-swe-agent`.

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
```

---

## ▶️ Run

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

---

## 📁 Project structure

```
resume-generator/
├── app.py                 # FastAPI server
├── streamlit_app.py       # Streamlit UI
├── models/
│   └── graph.py            # LangGraph pipeline (nodes + edges)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Next steps / enhancements

- 🔎 Add FAISS-retrieved few-shot examples of strong bullets to the Writer node (reuse BGE/FAISS RAG pattern)
- 📄 PDF export via `reportlab`
- 🗂️ Multiple resume format templates (ATS-friendly, modern, traditional)
- 📊 Swap in your own resume-ranking scorer for JD-Matcher instead of LLM-judged scoring
