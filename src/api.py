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

Run with:
    uvicorn api:app --reload --port 8000

Requires: pip install fastapi uvicorn
(plus everything llm_generate.py / rerank.py already need)
"""
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import (
    AuthenticationError, RateLimitError, APIConnectionError, APIError,
)

from rerank import Reranker
from llm_generate import generate_answer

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


class ChatRequest(BaseModel):
    query: str


@app.post("/chat")
def chat(body: ChatRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")

    try:
        result = generate_answer(body.query, reranker)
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


@app.get("/health")
def health():
    return {"status": "ok", "strategy": STRATEGY}