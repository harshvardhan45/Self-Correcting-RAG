from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.rag import ingest_texts
from app.graph import copilot_graph

app = FastAPI(title="Self-Correcting Docs Copilot")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class DocItem(BaseModel):
    source: str
    content: str


class IngestRequest(BaseModel):
    documents: list[DocItem]


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    count = ingest_texts([d.model_dump() for d in req.documents])
    return {"status": "indexed", "chunks_added": count}


@app.post("/chat")
def chat(req: ChatRequest):
    result = copilot_graph.invoke({
        "question": req.question,
        "search_query": req.question,
        "documents": [],
        "generation": "",
        "retry_count": 0,
        "trace": [],
    })
    return {
        "answer": result["generation"],
        "sources": list({d.metadata.get("source", "unknown") for d in result["documents"]}),
        "retries": result["retry_count"],
        "rewritten_query": result["search_query"] if result["retry_count"] else None,
        "trace": result["trace"],
    }
