"""
Phase 4b: cross-encoder reranking.

Two stages, deliberately:
1. Vector search (cheap, fast) retrieves a wider candidate pool —
   candidate_n=10 by default — of PLAUSIBLE chunks.
2. A cross-encoder (slower, but much more accurate) reads the query
   and each candidate chunk TOGETHER and scores relevance directly,
   then we keep only the top final_k after reranking.

This is the standard "retrieve then rerank" pattern, and it's the
right fix for the specific failure mode Phase 3 surfaced: a short,
vaguely-related chunk outranking the real answer. Pure vector search
scores each chunk in isolation against the query, so a generic chunk
can accidentally look similar enough. A cross-encoder judges relevance
directly, so it's much better at telling "vaguely related" apart from
"actually answers this."

Model choice: cross-encoder/ms-marco-MiniLM-L-6-v2 — small, free,
the standard default reranker, trained specifically for passage
relevance ranking (not general sentence similarity like the embedding
model is).
"""
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import json
from embed_index import MODEL_NAME

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, strategy: str, embed_model_name: str = MODEL_NAME,
                 reranker_model_name: str = RERANKER_MODEL):
        self.embed_model = SentenceTransformer(embed_model_name)
        self.index = faiss.read_index(f"index_{strategy}.faiss")
        with open(f"metadata_{strategy}.json") as f:
            self.metadata = json.load(f)
        self.cross_encoder = CrossEncoder(reranker_model_name)

    def search(self, query: str, candidate_n: int = 10, final_k: int = 5):
        # Stage 1: cheap vector search for a wider candidate pool
        q_emb = self.embed_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        _, ids = self.index.search(q_emb, candidate_n)
        candidate_ids = [int(i) for i in ids[0] if i != -1]
        candidates = [self.metadata[i] for i in candidate_ids]

        # Stage 2: cross-encoder scores (query, chunk) pairs directly.
        # IMPORTANT: use the same title-prefixed contextual text the
        # embedding step uses, not raw chunk_text alone. Without this,
        # the reranker judges chunks with LESS context than the vector
        # search that fed it candidates — which can actively undo the
        # contextual-embedding fix instead of building on it. This is
        # exactly what happened on the first run: hit@1 dropped from
        # 80% to 60% instead of improving, because the reranker was
        # working with less information, not more.
        pairs = [
            [query, f"{c['section_title']}: {c['chunk_text']}" if c["section_title"] else c["chunk_text"]]
            for c in candidates
        ]
        scores = self.cross_encoder.predict(pairs)

        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return ranked[:final_k]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python rerank.py <strategy> <your query here>")
        sys.exit(1)
    strategy = sys.argv[1]
    query = " ".join(sys.argv[2:])

    reranker = Reranker(strategy)
    results = reranker.search(query)
    print(f"\nQuery: {query!r}  (strategy={strategy}, reranked)\n")
    for score, chunk in results:
        print(f"[{score:.4f}] page={chunk['page_number']} section={chunk['section_title']!r}")
        print("  " + chunk["chunk_text"][:150].replace("\n", " "))
        print()