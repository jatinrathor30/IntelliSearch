import json
import math
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer

from backend.retrieval.faiss_search import (
    MODEL_NAME,
    CANDIDATE_K,
    HYBRID_TOP_K,
    RERANK_TOP_K,
    RRF_K,
    load_faiss_index,
    hybrid_search,
    apply_source_name_boost,
)
from backend.retrieval.bm25_search import build_bm25_index
from backend.reranking.reranker import load_reranker, rerank_results


K = 5
RECALL_K = 10
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "test_questions.json"


def normalize_source(source):
    """Normalize a filename/path for exact source matching."""

    source = str(source).replace("\\", "/").split("/")[-1].strip().lower()
    return re.sub(r"^[0-9a-f]{32}_", "", source)


def unique_pages(results):
    """Keep the highest-ranked result for each source/page pair."""

    unique = []
    seen = set()

    for result in results:
        key = (
            normalize_source(result.get("source", "")),
            result.get("page_number"),
        )

        if key not in seen:
            seen.add(key)
            unique.append(result)

    return unique


def relevant_page_set(test_case):
    """Return unique normalized source/page pairs from ground truth."""

    return {
        (normalize_source(item["source"]), int(item["page"]))
        for item in test_case.get("relevant_pages", [])
    }


def is_relevant(result, test_case):
    key = (
        normalize_source(result.get("source", "")),
        result.get("page_number"),
    )
    return key in relevant_page_set(test_case)


def precision_at_k(results, test_case, k):
    """
    Fixed-denominator Precision@K.

    Missing result positions count as non-relevant. This keeps the
    denominator equal to K even when fewer than K unique pages exist.
    """

    if k <= 0:
        return 0.0

    top_results = results[:k]
    hits = sum(
        is_relevant(result, test_case)
        for result in top_results
    )

    return hits / k


def recall_at_k(results, test_case, k):
    relevant = relevant_page_set(test_case)

    if not relevant or k <= 0:
        return 0.0

    hits = sum(
        is_relevant(result, test_case)
        for result in results[:k]
    )

    return hits / len(relevant)


def hit_rate_at_k(results, test_case, k):
    if k <= 0:
        return 0.0

    return float(
        any(is_relevant(result, test_case) for result in results[:k])
    )


def reciprocal_rank(results, test_case, k):
    if k <= 0:
        return 0.0

    for rank, result in enumerate(results[:k], start=1):
        if is_relevant(result, test_case):
            return 1.0 / rank

    return 0.0


def ndcg_at_k(results, test_case, k):
    """
    Binary-relevance Normalized Discounted Cumulative Gain@K.

    Relevant pages receive gain 1; non-relevant pages receive gain 0.
    """

    if k <= 0:
        return 0.0

    relevant_count = len(relevant_page_set(test_case))
    if relevant_count == 0:
        return 0.0

    dcg = 0.0
    for rank, result in enumerate(results[:k], start=1):
        if is_relevant(result, test_case):
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(relevant_count, k)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_questions = json.load(file)

    if not isinstance(test_questions, list) or not test_questions:
        raise ValueError(
            f"Evaluation dataset must be a non-empty JSON list: {DATASET_PATH}"
        )

    print("Retrieval configuration:")
    print("  CANDIDATE_K:", CANDIDATE_K)
    print("  HYBRID_TOP_K:", HYBRID_TOP_K)
    print("  RERANK_TOP_K:", RERANK_TOP_K)
    print("  Precision / ranking K:", K)
    print("  Recall K:", RECALL_K)

    print("\nLoading FAISS index...")
    index, metadata = load_faiss_index()

    print("Loading embedding model...")
    embedding_model = SentenceTransformer(MODEL_NAME, device="cpu")

    print("Building BM25 index...")
    bm25 = build_bm25_index(metadata)

    print("Loading cross-encoder reranker...")
    reranker = load_reranker()

    print("RAG components loaded successfully!")

    evaluation_results = []

    for test_case in test_questions:
        query = test_case["question"]

        print("\n" + "=" * 70)
        print("Question:", query)

        retrieved = hybrid_search(
            query,
            index,
            metadata,
            embedding_model,
            bm25,
            top_k=HYBRID_TOP_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )

        reranked = rerank_results(
            query,
            retrieved,
            reranker,
            top_k=RERANK_TOP_K,
        )
        reranked = apply_source_name_boost(query, reranked)

        # Keep up to 10 unique pages so Recall@10 can be measured.
        # Top-5 metrics still use only the first five pages.
        page_results = unique_pages(reranked)[:RECALL_K]

        precision_1 = precision_at_k(page_results, test_case, 1)
        precision_5 = precision_at_k(page_results, test_case, K)
        recall_5 = recall_at_k(page_results, test_case, K)
        recall_10 = recall_at_k(page_results, test_case, RECALL_K)
        hit_rate_5 = hit_rate_at_k(page_results, test_case, K)
        mrr_5 = reciprocal_rank(page_results, test_case, K)
        ndcg_5 = ndcg_at_k(page_results, test_case, K)

        evaluation_results.append({
            "question": query,
            "precision_at_1": precision_1,
            "precision_at_5": precision_5,
            "recall_at_5": recall_5,
            "recall_at_10": recall_10,
            "hit_rate_at_5": hit_rate_5,
            "mrr_at_5": mrr_5,
            "ndcg_at_5": ndcg_5,
            "retrieved_pages": [
                {
                    "rank": rank,
                    "source": result.get("source"),
                    "page": result.get("page_number"),
                    "relevant": is_relevant(result, test_case),
                    "rerank_score": result.get("rerank_score"),
                }
                for rank, result in enumerate(page_results, start=1)
            ],
        })

        print("\nExpected relevant pages:")
        for source, page in sorted(relevant_page_set(test_case)):
            print(f"  {source} | Page {page}")

        print("\nRetrieved pages:")
        for rank, result in enumerate(page_results, start=1):
            print(
                f"Rank {rank}: {result.get('source')} | "
                f"Page {result.get('page_number')} | "
                f"Relevant: {is_relevant(result, test_case)} | "
                f"Rerank score: {result.get('rerank_score')}"
            )

        print(f"\nPrecision@1: {precision_1:.4f}")
        print(f"Precision@{K}: {precision_5:.4f}")
        print(f"Recall@{K}:    {recall_5:.4f}")
        print(f"Recall@{RECALL_K}:   {recall_10:.4f}")
        print(f"Hit Rate@{K}:  {hit_rate_5:.4f}")
        print(f"MRR@{K}:       {mrr_5:.4f}")
        print(f"nDCG@{K}:      {ndcg_5:.4f}")

    total = len(evaluation_results)

    summary = {
        "total_questions": total,
        "k": K,
        "retrieval_configuration": {
            "candidate_k": CANDIDATE_K,
            "hybrid_top_k": HYBRID_TOP_K,
            "rerank_top_k": RERANK_TOP_K,
            "rrf_k": RRF_K,
            "source_aware_ordering": True,
        },
        "precision_at_1": (
            sum(item["precision_at_1"] for item in evaluation_results) / total
        ),
        "precision_at_k": (
            sum(item["precision_at_5"] for item in evaluation_results) / total
        ),
        "recall_at_5": (
            sum(item["recall_at_5"] for item in evaluation_results) / total
        ),
        "recall_at_10": (
            sum(item["recall_at_10"] for item in evaluation_results) / total
        ),
        "hit_rate_at_5": (
            sum(item["hit_rate_at_5"] for item in evaluation_results) / total
        ),
        "mrr_at_k": (
            sum(item["mrr_at_5"] for item in evaluation_results) / total
        ),
        "ndcg_at_k": (
            sum(item["ndcg_at_5"] for item in evaluation_results) / total
        ),
        "results": evaluation_results,
    }

    report_path = BASE_DIR / "retrieval_evaluation_report.json"
    report_path.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("RAG PAGE-LEVEL EVALUATION SUMMARY")
    print("=" * 70)
    print("Total questions:", total)
    print(f"Precision@1:   {summary['precision_at_1']:.4f}")
    print(f"Precision@{K}:   {summary['precision_at_k']:.4f}")
    print(f"Recall@{K}:      {summary['recall_at_5']:.4f}")
    print(f"Recall@{RECALL_K}:     {summary['recall_at_10']:.4f}")
    print(f"Hit Rate@{K}:    {summary['hit_rate_at_5']:.4f}")
    print(f"MRR@{K}:         {summary['mrr_at_k']:.4f}")
    print(f"nDCG@{K}:        {summary['ndcg_at_k']:.4f}")
    print("Report saved to:", report_path)


if __name__ == "__main__":
    main()
