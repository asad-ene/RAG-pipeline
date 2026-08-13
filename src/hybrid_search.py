"""
Phase 4: hybrid search — combine vector (FAISS) and keyword (BM25) results.

Combination method: Reciprocal Rank Fusion (RRF), a standard technique
for merging rankings from different retrieval systems. Instead of
comparing BM25 scores and cosine similarity directly (incompatible
scales — one is unbounded term-frequency weighting, the other is
-1 to 1), RRF uses each result's RANK within its own list:

    score = 1 / (RRF_K + rank)

...summed across both lists. A chunk that appears near the top of
EITHER list gets a meaningful boost; a chunk appearing near the top of
BOTH lists gets the strongest combined score. RRF_K=60 is the standard
default from the original RRF paper — it just dampens how much rank 1
dominates over rank 2, 3, etc.
"""
import faiss
import pickle
import json
from sentence_transformers import SentenceTransformer
from embed_index import MODEL_NAME

RRF_K = 60


class HybridSearcher:
    """
    Loads the vector index, metadata, and BM25 index once, so repeated
    queries (e.g. across an eval set) don't reload the model/index
    from disk every single time.
    """

    def __init__(self, strategy: str, model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(f"index_{strategy}.faiss")
        with open(f"metadata_{strategy}.json") as f:
            self.metadata = json.load(f)
        with open(f"bm25_{strategy}.pkl", "rb") as f:
            self.bm25 = pickle.load(f)["bm25"]

    def _vector_ranked_ids(self, query: str, top_n: int) -> list[int]:
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        _, ids = self.index.search(q_emb, top_n)
        return [int(idx) for idx in ids[0] if idx != -1]

    def _bm25_ranked_ids(self, query: str, top_n: int) -> list[int]:
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return ranked[:top_n]

    def search(self, query: str, top_n: int = 10, final_k: int = 5):
        """
        Pulls top_n candidates from EACH system, fuses via RRF, returns
        the top final_k after fusion. top_n > final_k on purpose — you
        want a wider candidate pool before fusion narrows it down.
        """
        vec_ids = self._vector_ranked_ids(query, top_n)
        bm25_ids = self._bm25_ranked_ids(query, top_n)

        rrf_scores = {}
        for rank, idx in enumerate(vec_ids):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(bm25_ids):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:final_k]
        return [(score, self.metadata[idx]) for idx, score in fused]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python hybrid_search.py <strategy> <your query here>")
        sys.exit(1)
    strategy = sys.argv[1]
    query = " ".join(sys.argv[2:])

    searcher = HybridSearcher(strategy)
    results = searcher.search(query)
    print(f"\nQuery: {query!r}  (strategy={strategy}, hybrid)\n")
    for score, chunk in results:
        print(f"[{score:.4f}] page={chunk['page_number']} section={chunk['section_title']!r}")
        print("  " + chunk["chunk_text"][:150].replace("\n", " "))
        print()