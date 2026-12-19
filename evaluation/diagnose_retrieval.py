import json
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer

from backend.retrieval.faiss_search import (
    MODEL_NAME,
    CANDIDATE_K,
    HYBRID_TOP_K,
    RRF_K,
    RERANK_TOP_K,
    load_faiss_index,
    hybrid_search,
)
from backend.retrieval.bm25_search import build_bm25_index
from backend.reranking.reranker import load_reranker, rerank_results


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "test_questions.json"
REPORT_PATH = BASE_DIR / "retrieval_diagnostic_report.json"

# Focus only on the two queries with missing evidence.
FOCUS_QUESTIONS = [
    "What is the yearly learning and certification allowance?",
    "How many days per week can eligible employees work remotely?",
]

FINAL_PAGE_K = 5


def normalize_source(source):
    source = str(source).replace("\\", "/").split("/")[-1].strip().lower()
    return re.sub(r"^[0-9a-f]{32}_", "", source)


def page_key(result):
    return (
        normalize_source(result.get("source", "")),
        result.get("page_number"),
    )


def relevant_page_set(test_case):
    return {
        (normalize_source(item["source"]), int(item["page"]))
        for item in test_case.get("relevant_pages", [])
    }


def unique_pages(results):
    unique = []
    seen = set()
    for result in results:
        key = page_key(result)
        if key not in seen:
            seen.add(key)
            unique.append(result)
    return unique


def score_fields(result):
    """Show numeric score/rank fields without assuming their exact names."""
    output = {}
    for key, value in result.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            output[key] = round(float(value), 6)
    return output


def print_stage(title, results, relevant):
    print("\n" + "-" * 88)
    print(title)
    print("-" * 88)
    for rank, result in enumerate(results, start=1):
        key = page_key(result)
        marker = "  <== EXPECTED PAGE" if key in relevant else ""
        print(
            f"{rank:02d}. {result.get('source')} | "
            f"Page {result.get('page_number')} | "
            f"Scores: {score_fields(result)}{marker}"
        )
        text = str(result.get("text", result.get("content", ""))).replace("\n", " ")
        if text:
            print("    Text:", text[:260])


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_questions = json.load(file)

    selected = [
        case for case in test_questions
        if case.get("question") in FOCUS_QUESTIONS
    ]

    missing = [q for q in FOCUS_QUESTIONS
               if not any(c.get("question") == q for c in selected)]
    if missing:
        raise ValueError(
            "These questions were not found in evaluation/test_questions.json: "
            + "; ".join(missing)
        )

    print("Loading FAISS index...")
    index, metadata = load_faiss_index()

    print("Loading embedding model...")
    embedding_model = SentenceTransformer(MODEL_NAME, device="cpu")

    print("Building BM25 index...")
    bm25 = build_bm25_index(metadata)

    print("Loading cross-encoder reranker...")
    reranker = load_reranker()
    print("\nDiagnostic components loaded.")

    report = []

    for test_case in selected:
        query = test_case["question"]
        relevant = relevant_page_set(test_case)

        print("\n\n" + "=" * 88)
        print("QUERY:", query)
        print("=" * 88)

        # Stage 1: Hybrid retrieval, unchanged settings.
        hybrid = hybrid_search(
            query,
            index,
            metadata,
            embedding_model,
            bm25,
            top_k=HYBRID_TOP_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )
        print_stage("STAGE 1 — HYBRID CANDIDATES", hybrid, relevant)

        # Stage 2: rerank every hybrid candidate so we can see whether
        # relevant pages are present but ranked below the usual cutoff.
        reranked_all = rerank_results(
            query,
            hybrid,
            reranker,
            top_k=len(hybrid),
        )
        print_stage("STAGE 2 — ALL RERANKED CANDIDATES", reranked_all, relevant)

        # Stage 3A: reproduce the current evaluator exactly:
        # first keep RERANK_TOP_K chunks, then deduplicate source/page pairs.
        current_cutoff_chunks = reranked_all[:RERANK_TOP_K]
        current_pipeline_pages = unique_pages(current_cutoff_chunks)[:FINAL_PAGE_K]
        print_stage(
            f"STAGE 3A — CURRENT PIPELINE (TOP {RERANK_TOP_K} CHUNKS, "
            f"THEN UNIQUE PAGES)",
            current_pipeline_pages,
            relevant,
        )

        # Stage 3B: show the best possible page coverage if we look beyond
        # the current reranker cutoff. This is diagnostic only.
        pages = unique_pages(reranked_all)
        final_pages = pages[:FINAL_PAGE_K]
        print_stage(
            f"STAGE 3B — UNIQUE PAGES FROM ALL RERANKED CHUNKS (TOP {FINAL_PAGE_K})",
            final_pages,
            relevant,
        )

        hybrid_relevant = [
            (rank, result) for rank, result in enumerate(hybrid, start=1)
            if page_key(result) in relevant
        ]
        reranked_relevant = [
            (rank, result) for rank, result in enumerate(reranked_all, start=1)
            if page_key(result) in relevant
        ]
        page_ranks = {}
        for rank, result in enumerate(pages, start=1):
            page_ranks.setdefault(page_key(result), rank)

        expected_diagnostics = []
        for expected in sorted(relevant):
            expected_diagnostics.append({
                "source": expected[0],
                "page": expected[1],
                "hybrid_chunk_ranks": [
                    rank for rank, result in hybrid_relevant
                    if page_key(result) == expected
                ],
                "reranked_chunk_ranks": [
                    rank for rank, result in reranked_relevant
                    if page_key(result) == expected
                ],
                "unique_page_rank": page_ranks.get(expected),
                "in_current_pipeline_top_5": expected in {
                    page_key(result) for result in current_pipeline_pages
                },
                "in_all_reranked_unique_top_5": expected in {
                    page_key(result) for result in final_pages
                },
            })

        report.append({
            "question": query,
            "hybrid_candidate_count": len(hybrid),
            "reranked_candidate_count": len(reranked_all),
            "expected_page_diagnostics": expected_diagnostics,
            "hybrid_candidates": [
                {
                    "rank": rank,
                    "source": result.get("source"),
                    "page": result.get("page_number"),
                    "scores": score_fields(result),
                }
                for rank, result in enumerate(hybrid, start=1)
            ],
            "reranked_candidates": [
                {
                    "rank": rank,
                    "source": result.get("source"),
                    "page": result.get("page_number"),
                    "scores": score_fields(result),
                }
                for rank, result in enumerate(reranked_all, start=1)
            ],
        })

        print("\nEXPECTED PAGE RANK SUMMARY")
        for item in expected_diagnostics:
            print(
                f"- {item['source']} | Page {item['page']}: "
                f"hybrid ranks={item['hybrid_chunk_ranks'] or 'NOT RETRIEVED'}, "
                f"reranked ranks={item['reranked_chunk_ranks'] or 'NOT RETRIEVED'}, "
                f"unique-page rank={item['unique_page_rank'] or 'NOT PRESENT'}, "
                f"in current pipeline={item['in_current_pipeline_top_5']}, "
                f"in all-reranked top {FINAL_PAGE_K}={item['in_all_reranked_unique_top_5']}"
            )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\nDiagnostic report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
