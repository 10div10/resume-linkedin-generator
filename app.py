from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from models.graph import resume_graph
from models.pdf_utils import extract_text_from_pdf

load_dotenv()

app = FastAPI(title="Resume / LinkedIn Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    raw_input: str
    target_jd: str = ""
    mode: str = "resume"  # "resume" or "linkedin"


@app.post("/api/generate")
def generate(req: GenerateRequest):
    result = resume_graph.invoke({
        "raw_input": req.raw_input,
        "target_jd": req.target_jd,
        "mode": req.mode,
    })
    return {
        "final_output": result["final_output"],
        "jd_match_score": result.get("jd_match_score"),
        "revisions": result.get("revision_count"),
    }


@app.post("/api/generate-from-pdf")
async def generate_from_pdf(
    file: UploadFile = File(...),
    target_jd: str = Form(""),
    mode: str = Form("resume"),
):
    file_bytes = await file.read()
    try:
        raw_text = extract_text_from_pdf(file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = resume_graph.invoke({
        "raw_input": raw_text,
        "target_jd": target_jd,
        "mode": mode,
    })
    return {
        "final_output": result["final_output"],
        "jd_match_score": result.get("jd_match_score"),
        "revisions": result.get("revision_count"),
    }


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
