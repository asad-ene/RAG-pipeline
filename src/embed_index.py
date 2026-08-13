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

Contextual embedding: we embed "section_title: chunk_text" instead of
raw chunk_text alone. This directly targets a failure mode Phase 3's
eval surfaced — short, generic chunks (e.g. a one-line list preamble
like "The main lubrication systems are: 1. Mist... 2. Wet sump...")
embed ambiguously on their own, so they were outranking the actual
detailed answer chunk for broader questions. Prepending the section
title gives the embedding model more to anchor the meaning on. The
original chunk_text (without the prepended title) is still what gets
stored and shown/passed to the LLM later — only the embedding INPUT
changes, not the chunk content itself.
"""
from sentence_transformers import SentenceTransformer
import faiss
import json
from common import load_chunks

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _contextual_text(chunk) -> str:
    """What actually gets embedded — title-prefixed, not just raw chunk_text."""
    if chunk.section_title:
        return f"{chunk.section_title}: {chunk.chunk_text}"
    return chunk.chunk_text


def build_index(chunks_path: str, index_out: str, metadata_out: str,
                 model_name: str = MODEL_NAME):
    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

    print(f"Loading embedding model: {model_name} (downloads once, then cached locally)")
    model = SentenceTransformer(model_name)

    texts = [_contextual_text(c) for c in chunks]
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