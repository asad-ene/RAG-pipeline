"""
Phase 2, part 2: BM25 keyword index.

Why this exists alongside the vector index: vector search is good at
semantic similarity ("lubrication" retrieves chunks about "oil
circulation" even without shared words). But it can miss exact-term
matches — a specific part name, an error code, an exact spec number —
where the literal keyword match matters more than meaning. BM25 (a
classic ranking algorithm, same family used by search engines before
embeddings existed) is strong exactly where vector search is weak.

Phase 4 (hybrid search) combines results from both instead of picking
one — that combination, not either index alone, is what gets used at
query time.
"""
from rank_bm25 import BM25Okapi
import pickle
from common import load_chunks


def build_bm25(chunks_path: str, out_path: str):
    chunks = load_chunks(chunks_path)
    # naive lowercase + whitespace tokenization — good enough for BM25,
    # which cares about term overlap, not linguistic structure
    tokenized = [c.chunk_text.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)

    with open(out_path, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": [c.__dict__ for c in chunks]}, f)
    print(f"Saved BM25 index ({len(chunks)} chunks) -> {out_path}")


if __name__ == "__main__":
    import sys
    strategy = sys.argv[1] if len(sys.argv) > 1 else "structural"
    build_bm25(f"chunks_{strategy}.json", f"bm25_{strategy}.pkl")
