"""
Phase 4b eval: measures hit-rate for reranked retrieval (vector search
-> cross-encoder rerank), using the same eval set and metric as
eval_retrieval.py and eval_hybrid.py — directly comparable to both.
"""
from rerank import Reranker
from eval_retrieval import load_eval_set, print_summary, _expected_substrings
import json


def run_eval_rerank(strategy: str, eval_set: list[dict], k: int = 5, candidate_n: int = 10) -> dict:
    reranker = Reranker(strategy)

    results = []
    hits_at_1 = 0
    hits_at_k = 0

    for item in eval_set:
        question = item["question"]
        expected_list = _expected_substrings(item)

        retrieved = reranker.search(question, candidate_n=candidate_n, final_k=k)
        found_at_rank = None
        for rank, (score, chunk) in enumerate(retrieved, start=1):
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
            "found_at_rank": found_at_rank,
            "top_result_section": retrieved[0][1]["section_title"] if retrieved else None,
        })

    n = len(eval_set)
    return {
        "strategy": f"{strategy}_reranked",
        "n_questions": n,
        "hit_rate_at_1": round(hits_at_1 / n, 3),
        "hit_rate_at_k": round(hits_at_k / n, 3),
        "k": k,
        "details": results,
    }


if __name__ == "__main__":
    eval_set = load_eval_set()
    print(f"Loaded {len(eval_set)} eval questions")

    summary = run_eval_rerank("structural", eval_set)
    print_summary(summary)

    with open("eval_results_reranked.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved -> eval_results_reranked.json")
    print("Compare against eval_results.json's 'structural' entry (pure vector, no rerank).")