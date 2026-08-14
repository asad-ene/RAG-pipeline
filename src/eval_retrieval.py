"""
Phase 3: the actual accuracy measurement.

Everything before this phase was "does this look reasonable" (eyeballing
search.py output). This is where opinion stops mattering and numbers
decide.

Method: for each question in eval_set.json, run retrieval (top-k=5) and
check whether ANY of the returned chunks contains an expected answer
substring. This is a standard retrieval metric called "hit-rate@k" —
did the system successfully surface the right passage within the top k
results, regardless of exact rank.

Each question can list MULTIPLE acceptable substrings, not just one.
This matters for broad/enumerative questions ("how does an engine get
cooled down") that genuinely have more than one chunk in the document
that correctly answers them — e.g. an Air Cooling explanation AND a
separate Cooling System Comparison section might both be valid answers.
A single rigid expected phrase would wrongly mark a correct retrieval
as a miss just because it found a DIFFERENT valid answer than the one
you happened to write down. Use "expected_answer_substrings": [...] for
these; the older single-string "expected_answer_substring" key still
works for questions that really do have one canonical answer location.

We also track hit-rate@1 (was it the very top result) separately,
because for a real product, "the answer is in the top 5" and "the
answer is the first result" are very different user experiences.
"""
from sentence_transformers import SentenceTransformer
import faiss
import json
from embed_index import MODEL_NAME


def load_eval_set(path: str = "eval_set.json") -> list[dict]:
    with open(path) as f:
        return json.load(f)


def _expected_substrings(item: dict) -> list[str]:
    """Normalizes either eval_set key style into a list of acceptable substrings."""
    if "expected_answer_substrings" in item:
        return [s.lower() for s in item["expected_answer_substrings"]]
    return [item["expected_answer_substring"].lower()]


def run_eval(strategy: str, eval_set: list[dict], k: int = 5,
             model_name: str = MODEL_NAME) -> dict:
    model = SentenceTransformer(model_name)
    index = faiss.read_index(f"index_{strategy}.faiss")
    with open(f"metadata_{strategy}.json") as f:
        metadata = json.load(f)

    results = []
    hits_at_1 = 0
    hits_at_k = 0

    for item in eval_set:
        question = item["question"]
        expected_list = _expected_substrings(item)

        q_emb = model.encode([question], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, ids = index.search(q_emb, k)

        retrieved_chunks = [metadata[idx] for idx in ids[0] if idx != -1]
        found_at_rank = None
        for rank, chunk in enumerate(retrieved_chunks, start=1):
            chunk_text_lower = chunk["chunk_text"].lower()
            if any(exp in chunk_text_lower for exp in expected_list):
                found_at_rank = rank
                break

        if found_at_rank == 1:
            hits_at_1 += 1
        if found_at_rank is not None:
            hits_at_k += 1

        results.append({
            "question": question,
            "found_at_rank": found_at_rank,  # None means not found in top-k at all
            "top_result_section": retrieved_chunks[0]["section_title"] if retrieved_chunks else None,
        })

    n = len(eval_set)
    summary = {
        "strategy": strategy,
        "n_questions": n,
        "hit_rate_at_1": round(hits_at_1 / n, 3),
        "hit_rate_at_k": round(hits_at_k / n, 3),
        "k": k,
        "details": results,
    }
    return summary


def print_summary(summary: dict):
    print(f"\n=== {summary['strategy'].upper()} ===")
    print(f"hit-rate@1 (correct chunk was the TOP result): {summary['hit_rate_at_1']*100:.1f}%")
    print(f"hit-rate@{summary['k']} (correct chunk was ANYWHERE in top {summary['k']}): "
          f"{summary['hit_rate_at_k']*100:.1f}%")
    misses = [d for d in summary["details"] if d["found_at_rank"] is None]
    if misses:
        print(f"\nQuestions that MISSED entirely (not in top {summary['k']} at all):")
        for m in misses:
            print(f"  - {m['question']}")


if __name__ == "__main__":
    eval_set = load_eval_set()
    print(f"Loaded {len(eval_set)} eval questions")

    naive_summary = run_eval("naive", eval_set)
    structural_summary = run_eval("structural", eval_set)

    print_summary(naive_summary)
    print_summary(structural_summary)

    with open("eval_results.json", "w") as f:
        json.dump({"naive": naive_summary, "structural": structural_summary}, f, indent=2)
    print("\nFull details saved -> eval_results.json")