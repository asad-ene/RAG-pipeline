"""
Phase 6: the missing link between the Next.js frontend and the Python
RAG pipeline.

The frontend's /api/chat route expects POST /chat -> {answer, sources}
on http://localhost:8000. This is that server.

Loads the Reranker ONCE at startup (not per-request) — the FAISS
index, metadata, embedding model, and cross-encoder are all loaded
into memory once and reused across requests. Loading them per-request
would work but add several seconds of model-loading latency to every
single question, which defeats the point of Groq being fast.

Phase 7 addition: per-session document uploads.
Session isolation is deliberate: uploads are private to whoever
uploaded them, never merged with the shared manual index or with
other sessions. Sessions live in memory only (a plain dict) — nothing
is persisted to disk, and everything is lost on server restart. That
tradeoff is fine for a prototype; if this needs to survive restarts
or scale across multiple server processes later, the session store is
the one piece that would need to move to something like Redis.

Run with:
    uvicorn api:app --reload --port 8000

Requires: pip install fastapi uvicorn python-multipart
(plus everything llm_generate.py / rerank.py already need)
"""
import logging
import tempfile
import uuid
import os
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import (
    AuthenticationError, RateLimitError, APIConnectionError, APIError,
)

from rerank import Reranker
from llm_generate import generate_answer
from ingest import ingest_document
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Lab Manual RAG API")

# Next.js dev server runs on localhost:3000 by default — needs CORS
# permission to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Loaded once at startup. Change strategy here if you ever want the
# API to serve from the naive index instead — everything downstream
# (generate_answer, the frontend) doesn't care which one it is.
STRATEGY = "structural"
print(f"Loading {STRATEGY} reranker (embedding model, FAISS index, cross-encoder)...")
reranker = Reranker(STRATEGY)
print("Ready.")

# session_id -> {"reranker": Reranker, "filename": str}
# In-memory only. See module docstring for the persistence tradeoff.
sessions: dict[str, dict] = {}


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None


def _get_retriever(session_id: str | None) -> Reranker:
    """
    Session with an uploaded doc -> query that doc alone.
    No session_id at all -> the shared manual reranker (normal case,
    e.g. a fresh chat with no upload).

    A session_id that WAS provided but isn't found is different from
    no session_id at all — it usually means the server restarted
    (uvicorn --reload, or a manual restart) since the upload, wiping
    the in-memory session store, while the frontend still thinks it's
    attached to that document. Silently falling back to the manual in
    that case would answer from the WRONG document with no signal
    anything's wrong — so this raises instead, and the frontend should
    show something like "please re-upload, your session expired."
    """
    if session_id is None:
        return reranker
    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="This document session has expired (likely a server restart). Please re-upload the file.",
        )
    return sessions[session_id]["reranker"]


@app.post("/chat")
def chat(body: ChatRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")

    retriever = _get_retriever(body.session_id)

    try:
        result = generate_answer(body.query, retriever)
    except RuntimeError as e:
        # Config problem (e.g. missing GROQ_API_KEY) — not the user's fault,
        # so don't expose internals, but log the real cause server-side.
        logger.error(f"Configuration error: {e}")
        raise HTTPException(status_code=500, detail="Server configuration error. Contact the administrator.")
    except AuthenticationError as e:
        logger.error(f"Groq authentication failed: {e}")
        raise HTTPException(status_code=500, detail="Server authentication error with the LLM provider.")
    except RateLimitError as e:
        logger.warning(f"Groq rate limit hit: {e}")
        raise HTTPException(status_code=503, detail="Too many requests right now — please try again shortly.")
    except APIConnectionError as e:
        logger.error(f"Could not reach Groq API: {e}")
        raise HTTPException(status_code=503, detail="Could not reach the LLM service. Please try again.")
    except APIError as e:
        logger.error(f"Groq API error: {e}")
        raise HTTPException(status_code=502, detail="The LLM service returned an error. Please try again.")
    except Exception:
        # Anything unforeseen — never leak the raw exception/traceback to
        # the client, but keep the real cause in server logs for debugging.
        logger.exception("Unexpected error in /chat")
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")

    return result


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """
    Accepts a PDF, runs it through ingest_document() (extract -> chunk
    with structural/naive fallback), builds an in-memory Reranker for
    it using the ALREADY-LOADED shared models (no reloading 80MB+
    models per upload), and stores it under a new session_id.

    Returns session_id — the frontend must send this back on every
    /chat call to query this specific document.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported right now.")

    # Save to a temp file — ingest_document/extract_pdf expect a path,
    # not raw bytes, matching how the original manual was processed.
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        chunks = ingest_document(tmp_path)
    except Exception:
        logger.exception(f"Failed to ingest uploaded file {file.filename}")
        raise HTTPException(status_code=500, detail="Could not process this file.")
    finally:
        os.unlink(tmp_path)  # temp file's job is done either way

    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text found in this file.")

    session_reranker = Reranker.from_chunks(
        chunks,
        embed_model=reranker.embed_model,
        cross_encoder=reranker.cross_encoder,
    )

    session_id = str(uuid.uuid4())
    sessions[session_id] = {"reranker": session_reranker, "filename": file.filename}

    return {"session_id": session_id, "filename": file.filename, "chunk_count": len(chunks)}


@app.delete("/session/{session_id}")
def end_session(session_id: str):
    """Explicit cleanup — since sessions live in memory, they otherwise
    accumulate for the life of the server process."""
    sessions.pop(session_id, None)
    return {"status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok", "strategy": STRATEGY, "active_sessions": len(sessions)}