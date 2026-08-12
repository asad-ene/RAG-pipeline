"""
Phase 2, part 1: embed chunks and build a FAISS vector index.

Model choice: sentence-transformers/all-MiniLM-L6-v2
- 384-dim embeddings, ~80MB model, fast enough to run on CPU.
- Not the strongest embedding model that exists, but it's the standard
  "good enough, fast, free to run locally" default for freelance-scale
  RAG work — you're not paying per-embedding-call or needing a GPU.
- If Phase 3's eval numbers show retrieval quality is the bottleneck,
  swapping to a stronger model (e.g. bge-small-en, e5-small-v2) is a
  one-line change here — the rest of the pipeline doesn't care which
  model produced the vectors.

Why FAISS IndexFlatIP specifically: it's exact (brute-force) nearest
neighbor search, not an approximate index. For a few thousand chunks —
which is what a 50-150 page manual produces — exact search is fast
enough that there's no reason to trade accuracy for the speed
approximate indexes (IVF, HNSW) buy you. Those matter at 100k+ vectors,
not here.

Normalizing vectors + using inner product (IP) instead of raw L2
distance makes the similarity score equivalent to cosine similarity,
which is the standard choice for sentence embeddings.
"""
from sentence_transformers import SentenceTransformer
import faiss
import json
from common import load_chunks

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_index(chunks_path: str, index_out: str, metadata_out: str,
                 model_name: str = MODEL_NAME):
    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

    print(f"Loading embedding model: {model_name} (downloads once, then cached locally)")
    model = SentenceTransformer(model_name)

    texts = [c.chunk_text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    faiss.normalize_L2(embeddings)  # so inner product == cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, index_out)

    # Row i in the index corresponds to chunks[i] — save that mapping
    # so a search result (a row number) can be turned back into the
    # actual chunk text, page number, and section title.
    with open(metadata_out, "w") as f:
        json.dump([c.__dict__ for c in chunks], f, indent=2)

    print(f"Saved FAISS index: {index.ntotal} vectors, dim={embeddings.shape[1]} -> {index_out}")
    print(f"Saved metadata -> {metadata_out}")


if __name__ == "__main__":
    import sys
    strategy = sys.argv[1] if len(sys.argv) > 1 else "structural"
    build_index(
        chunks_path=f"chunks_{strategy}.json",
        index_out=f"index_{strategy}.faiss",
        metadata_out=f"metadata_{strategy}.json",
    )
