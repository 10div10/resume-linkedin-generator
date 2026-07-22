"""
LangGraph pipeline for Resume / LinkedIn Profile Generator.
Flow: Parser -> Writer -> JD-Matcher -> (Critic -> Writer)* -> Formatter
Same Planner/Worker/Critic-loop pattern as langgraph-swe-agent, powered by Groq.
"""

import os
import json
from typing import TypedDict, List, Literal

from langgraph.graph import StateGraph, END
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "llama-3.3-70b-versatile"


class ExperienceItem(TypedDict):
    role: str
    company: str
    duration: str
    raw_bullets: List[str]


class ResumeGenState(TypedDict):
    raw_input: str
    target_jd: str
    mode: Literal["resume", "linkedin"]
    parsed_experience: List[ExperienceItem]
    draft_bullets: List[str]
    jd_match_score: float
    critic_feedback: str
    revision_count: int
    final_output: str


def call_llm(system: str, user: str, json_mode: bool = False) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.4,
        response_format={"type": "json_object"} if json_mode else None,
    )
    return resp.choices[0].message.content


def parser_node(state: ResumeGenState) -> dict:
    system = (
        "Extract work experience from raw text into JSON. "
        'Return {"experience": [{"role":..., "company":..., "duration":..., '
        '"raw_bullets": [...]}]}. No commentary.'
    )
    out = call_llm(system, state["raw_input"], json_mode=True)
    parsed = json.loads(out)
    return {"parsed_experience": parsed["experience"], "revision_count": 0}


def writer_node(state: ResumeGenState) -> dict:
    feedback = state.get("critic_feedback", "")
    system = (
        "Rewrite resume bullets in XYZ format: "
        '"Accomplished X by doing Y, resulting in Z." '
        "Use strong action verbs, quantify impact wherever plausible. "
        'Return JSON: {"bullets": [...]}'
    )
    user = json.dumps(state["parsed_experience"])
    if feedback:
        user += f"\n\nApply this feedback from a previous review: {feedback}"

    out = call_llm(system, user, json_mode=True)
    bullets = json.loads(out)["bullets"]
    return {"draft_bullets": bullets}


def jd_matcher_node(state: ResumeGenState) -> dict:
    jd = state.get("target_jd", "")
    if not jd:
        return {"jd_match_score": 1.0}

    system = (
        "Score how well these resume bullets match the job description on a "
        "0-1 scale, considering skill overlap and keyword coverage. "
        'Return JSON: {"score": float, "missing_keywords": [...]}'
    )
    user = f"JOB DESCRIPTION:\n{jd}\n\nBULLETS:\n{json.dumps(state['draft_bullets'])}"
    out = call_llm(system, user, json_mode=True)
    result = json.loads(out)
    return {"jd_match_score": result["score"], "_missing": result.get("missing_keywords", [])}


def critic_node(state: ResumeGenState) -> dict:
    system = (
        "You are a resume critic. Given low JD-match bullets and missing "
        "keywords, write 2-3 concise, specific instructions to improve them. "
        "Plain text, no preamble."
    )
    user = (
        f"Bullets: {json.dumps(state['draft_bullets'])}\n"
        f"Missing keywords: {state.get('_missing', [])}"
    )
    feedback = call_llm(system, user)
    return {"critic_feedback": feedback, "revision_count": state["revision_count"] + 1}


def formatter_node(state: ResumeGenState) -> dict:
    if state["mode"] == "linkedin":
        system = (
            "Turn these resume bullets into a first-person LinkedIn "
            "'About' section: a short headline + 2-3 paragraph narrative "
            "summary. Warm, professional, no bullet points."
        )
    else:
        system = (
            "Format these into a clean resume experience section: "
            "bullet points only, no extra commentary."
        )
    final = call_llm(system, json.dumps(state["draft_bullets"]))
    return {"final_output": final}


def route_after_match(state: ResumeGenState) -> str:
    if state["jd_match_score"] >= 0.7 or state["revision_count"] >= 2:
        return "formatter"
    return "critic"


def build_graph():
    graph = StateGraph(ResumeGenState)
    graph.add_node("parser", parser_node)
    graph.add_node("writer", writer_node)
    graph.add_node("jd_matcher", jd_matcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("formatter", formatter_node)

    graph.set_entry_point("parser")
    graph.add_edge("parser", "writer")
    graph.add_edge("writer", "jd_matcher")
    graph.add_conditional_edges(
        "jd_matcher", route_after_match, {"critic": "critic", "formatter": "formatter"}
    )
    graph.add_edge("critic", "writer")
    graph.add_edge("formatter", END)
    return graph.compile()


resume_graph = build_graph()


if __name__ == "__main__":
    result = resume_graph.invoke({
        "raw_input": "Worked at Rainbow Enterprises as ML intern. Built a RAG "
                      "pipeline and a spam classifier.",
        "target_jd": "Looking for ML engineer with RAG, NLP, and classification experience.",
        "mode": "resume",
    })
    print(result["final_output"])
