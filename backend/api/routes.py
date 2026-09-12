from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from ..rag.pipeline import RAGPipeline

router = APIRouter()
_pipeline = None

class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline

@router.get("/health")
def health():
    return {"status": "ok"}

@router.post("/ingest")
def ingest():
    try:
        return get_pipeline().ingest()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@router.post("/ask")
def ask(request: AskRequest):
    try:
        return get_pipeline().ask(request.question.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
