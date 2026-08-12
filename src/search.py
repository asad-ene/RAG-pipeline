"""
Quick sanity-check: embed a query, see what the vector index returns.

This is NOT the Phase 3 eval harness — it doesn't measure accuracy, it
just lets you eyeball whether retrieval looks reasonable while you're
building things, the same way you'd manually check chunk output.
"""
from sentence_transformers import SentenceTransformer
import faiss
import json
from embed_index import MODEL_NAME


def search(query: str, index_path: str, metadata_path: str, k: int = 5,
           model_name: str = MODEL_NAME):
    model = SentenceTransformer(model_name)
    index = faiss.read_index(index_path)
    with open(metadata_path) as f:
        metadata = json.load(f)

    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, ids = index.search(q_emb, k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        results.append((float(score), metadata[idx]))
    return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python search.py <strategy> <your query here>")
        print('Example: python search.py structural what does the oil pump do')
        sys.exit(1)

    strategy = sys.argv[1]
    query = " ".join(sys.argv[2:])

    results = search(query, f"index_{strategy}.faiss", f"metadata_{strategy}.json")
    print(f"\nQuery: {query!r}  (strategy={strategy})\n")
    for score, chunk in results:
        print(f"[{score:.3f}] page={chunk['page_number']} section={chunk['section_title']!r}")
        print("  " + chunk["chunk_text"][:150].replace("\n", " "))
        print()
