"""HTTP service: POST /ask, GET /health, and a single-page demo at /."""

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from .answer import Assistant
from .corpus import load
from .llm import connect
from .search import Search


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = load(config.CORPUS)
    app.state.assistant = Assistant(Search(chunks), connect())
    app.state.documents = len({c.doc_id for c in chunks})
    app.state.retrieved = min(c.retrieved for c in chunks)
    yield


app = FastAPI(title="visa-rules-rag", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=500)


def log(payload: dict, question: str) -> None:
    """One line per request. The question itself is not stored: people type personal details into it."""
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "question_chars": len(question),
        "answered": payload["answered"],
        "reason": payload["reason"],
        "claims": len(payload["claims"]),
        **payload["usage"],
    }
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with config.LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


@app.post("/ask")
def ask(body: Question, request: Request) -> dict:
    try:
        payload = request.app.state.assistant.ask(body.question).public()
    except Exception as error:  # provider down, timed out or refused: the caller only needs to know that
        raise HTTPException(503, "The language model is not available right now.") from error
    log(payload, body.question)
    return payload


@app.get("/health")
def health(request: Request) -> dict:
    state = request.app.state
    return {
        "status": "ok",
        "documents": state.documents,
        "retrieved": state.retrieved,
        "model": config.LLM_MODEL,
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
