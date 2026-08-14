"""
Phase 5: generation. The last hop — take retrieved chunks and turn them
into an actual answer via an LLM.

Retriever: Reranker (rerank.py) by default. Chosen because it scored
best in your evals so far (structural + contextual embedding + rerank
> hybrid > pure vector). If a future eval shows HybridSearcher wins
for some question types, swap it in — generate_answer() only requires
whatever's passed in to expose `.search(query, ...) -> list[(score, chunk)]`,
which both Reranker and HybridSearcher already satisfy identically
(confirmed by eval_hybrid.py and eval_rerank.py calling them the same
way). No code here needs to change to switch retrievers.

Grounding policy: answer from the retrieved manual context first. If
the context doesn't contain the answer, the model MAY fall back to
its own general knowledge — but must say so explicitly, so a user
never mistakes a general-knowledge guess for something the manual
actually says. This is a deliberate choice (not "refuse if missing")
made because a lab-manual assistant is more useful if it can still
help with adjacent questions, as long as it's honest about the source.

Backend: Groq API (llama-3.1-8b-instant by default — fast, cheap,
good enough for straightforward Q&A over short retrieved context;
swap MODEL_NAME for a larger Groq-hosted model if answers need more
reasoning depth).
"""
import os
from groq import Groq
from rerank import Reranker

MODEL_NAME = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are a technical assistant answering questions about an automotive lab manual.

Rules:
1. Answer using ONLY the provided manual excerpts whenever they contain the answer. Be specific and cite the section (e.g. "According to Experiment No. 2 - Oil Pump...").
2. If the excerpts do NOT contain the answer, you may answer from your own general automotive knowledge — but you MUST clearly flag this, e.g. start that part with "The manual doesn't cover this, but generally speaking...". Never blend an unflagged guess into what looks like manual content.
3. Do not invent section names, page numbers, or quotes that aren't in the excerpts.
4. If you're not confident either way, say so rather than guessing silently.
"""


def build_context(chunks: list[dict], max_chars: int = 6000) -> str:
    """
    Formats retrieved chunks into a labeled context block the model
    can cite from. Truncates by character budget (crude but simple;
    swap for a token-based budget using tokens.py if context ever
    overflows Groq's limits with larger final_k).
    """
    parts = []
    used = 0
    for c in chunks:
        label = f"[page {c['page_number']}, section: {c['section_title'] or 'untitled'}]"
        block = f"{label}\n{c['chunk_text']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n---\n\n".join(parts)


def _get_client(client: Groq | None = None) -> Groq:
    """
    Resolves a Groq client, with a clear error instead of a raw KeyError
    if GROQ_API_KEY isn't set. A bare os.environ["GROQ_API_KEY"] would
    crash with an unhelpful KeyError; this gives whoever hits it (you,
    or the FastAPI layer catching this) an actionable message instead.
    """
    if client is not None:
        return client
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is not set. "
            "Get a free key at console.groq.com, then set it before running "
            "(e.g. on Windows: set GROQ_API_KEY=your_key_here)."
        )
    return Groq(api_key=api_key)


def generate_answer(query: str, retriever: Reranker, client: Groq | None = None,
                     model: str = MODEL_NAME, candidate_n: int = 10, final_k: int = 5) -> dict:
    """
    Full RAG turn: retrieve -> build context -> call Groq -> return
    answer plus the chunks it was grounded in (so a UI can show
    citations/sources alongside the answer).
    """
    client = _get_client(client)

    retrieved = retriever.search(query, candidate_n=candidate_n, final_k=final_k)
    chunks = [chunk for _score, chunk in retrieved]
    context = build_context(chunks)

    user_prompt = f"Manual excerpts:\n\n{context}\n\n---\n\nQuestion: {query}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,  # low temperature: this is fact-lookup, not creative writing
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": [
            {"page": c["page_number"], "section": c["section_title"]}
            for c in chunks
        ],
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python llm_generate.py <strategy> <your question here>")
        print("Requires GROQ_API_KEY set in your environment.")
        sys.exit(1)

    strategy = sys.argv[1]
    query = " ".join(sys.argv[2:])

    reranker = Reranker(strategy)
    result = generate_answer(query, reranker)

    print(f"\nQ: {query}\n")
    print(f"A: {result['answer']}\n")
    print("Sources:")
    for s in result["sources"]:
        print(f"  - page {s['page']}, {s['section']}")