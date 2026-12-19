import json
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
    hybrid_search
)

from backend.retrieval.bm25_search import build_bm25_index
from backend.reranking.reranker import (
    load_reranker,
    rerank_results
)
from backend.generation.llm import generate_answer


BASE_DIR = Path(__file__).resolve().parent
TEST_FILE = BASE_DIR / "test_questions.json"
REPORT_FILE = BASE_DIR / "answer_evaluation_report.json"


def normalize(text):
    """Normalize text for simple answer comparisons."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def normalize_source(source):
    """Normalize source names so citations can be compared reliably."""
    source = str(source).replace("\\", "/").split("/")[-1]
    source = source.strip().lower()

    # Remove a 32-character generated hash prefix, if present.
    source = re.sub(r"^[0-9a-f]{32}_", "", source)

    return source


def extract_citations(answer):
    """
    Extract unique source-page pairs from:
    1. Normal citation lists.
    2. Policy conflict reports.
    """
    citations = set()

    # Normal citations:
    # - document.pdf, Page 4
    normal_pattern = re.compile(
        r"^\s*-\s*(.+?\.pdf)\s*,\s*Page\s*(\d+)\s*$",
        re.IGNORECASE | re.MULTILINE
    )

    for match in normal_pattern.finditer(answer):
        source = normalize_source(match.group(1))
        page = str(int(match.group(2)))
        citations.add((source, page))

    # Conflict report citations:
    # Source: document.pdf
    # Pages: 3, 4
    conflict_pattern = re.compile(
        r"Source:\s*(.+?\.pdf)\s*\n"
        r"Pages:\s*([0-9,\s]+)",
        re.IGNORECASE
    )

    for match in conflict_pattern.finditer(answer):
        source = normalize_source(match.group(1))
        pages = re.findall(r"\d+", match.group(2))

        for page in pages:
            citations.add((source, str(int(page))))

    return citations


def evaluate_answer(answer, test_case):
    """Evaluate behaviour, answer facts and citation quality."""
    behavior = test_case.get("expected_behavior", "direct")
    normalized_answer = normalize(answer)

    # 1. Expected behaviour
    if behavior == "conflict":
        behavior_pass = "conflict" in normalized_answer
    else:
        behavior_pass = (
            "conflict" not in normalized_answer
            and "error generating answer" not in normalized_answer
            and "not found" not in normalized_answer
        )

    # 2. Expected answer facts
    expected_facts = test_case.get("expected_answer_contains", [])

    if behavior == "conflict":
        expected_facts = test_case.get("expected_conflict_values", [])

    facts_pass = all(
        normalize(fact) in normalized_answer
        for fact in expected_facts
    )

    # 3. Citation evaluation
    actual_citations = extract_citations(answer)

    expected_citations = {
        (
            normalize_source(item["source"]),
            str(int(item["page"]))
        )
        for item in test_case.get("expected_citations", [])
    }

    matched_citations = expected_citations & actual_citations
    missing_citations = expected_citations - actual_citations
    unexpected_citations = actual_citations - expected_citations

    matched_count = len(matched_citations)
    actual_count = len(actual_citations)
    expected_count = len(expected_citations)

    # Citation precision
    if actual_count:
        citation_precision = matched_count / actual_count
    else:
        citation_precision = 1.0 if expected_count == 0 else 0.0

    # Citation recall
    if expected_count:
        citation_recall = matched_count / expected_count
    else:
        citation_recall = 1.0 if actual_count == 0 else 0.0

    # Citation F1 score
    if citation_precision + citation_recall:
        citation_f1 = (
            2 * citation_precision * citation_recall
            / (citation_precision + citation_recall)
        )
    else:
        citation_f1 = 0.0

    # Exact citation match
    exact_citation_match = expected_citations == actual_citations

    return {
        "behavior_pass": behavior_pass,
        "facts_pass": facts_pass,
        # Existing citation_pass means exact match.
        "citation_pass": exact_citation_match,
        "citation_precision": round(citation_precision, 4),
        "citation_recall": round(citation_recall, 4),
        "citation_f1": round(citation_f1, 4),
        "exact_citation_match": exact_citation_match,
        "expected_citations": sorted(
            f"{source}, Page {page}"
            for source, page in expected_citations
        ),
        "actual_citations": sorted(
            f"{source}, Page {page}"
            for source, page in actual_citations
        ),
        "matched_citations": sorted(
            f"{source}, Page {page}"
            for source, page in matched_citations
        ),
        "missing_citations": sorted(
            f"{source}, Page {page}"
            for source, page in missing_citations
        ),
        "unexpected_citations": sorted(
            f"{source}, Page {page}"
            for source, page in unexpected_citations
        ),
        "total_expected_citations": expected_count,
        "total_actual_citations": actual_count,
        "total_matched_citations": matched_count
    }


def percentage(scores):
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores) * 100, 2)


def main():
    print("\n========== INTELLISEARCH ANSWER EVALUATION ==========")

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    print("Total test questions:", len(test_cases))

    # Load production retrieval components.
    print("\nLoading FAISS index...")
    index, metadata = load_faiss_index()

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("\nBuilding BM25 index...")
    bm25 = build_bm25_index(metadata)

    print("\nLoading reranker...")
    reranker = load_reranker()

    results = []
    behavior_scores = []
    fact_scores = []
    exact_match_scores = []

    total_matched = 0
    total_actual = 0
    total_expected = 0

    for number, test_case in enumerate(test_cases, start=1):
        question = test_case["question"]

        print("\n" + "=" * 65)
        print(f"TEST CASE {number}: {question}")
        print("=" * 65)

        # STEP 1: Hybrid retrieval
        retrieved = hybrid_search(
            question,
            index,
            metadata,
            embedding_model,
            bm25,
            top_k=HYBRID_TOP_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K
        )

        # STEP 2: Cross-encoder reranking
        reranked = rerank_results(
            question,
            retrieved,
            reranker,
            top_k=RERANK_TOP_K
        )

        # TEMPORARY DIAGNOSTIC:
        # Print the full Employee Handbook Page 1 chunks for the
        # remote-work and learning-allowance test questions.
        question_lower = question.lower()
        if "remote" in question_lower or "learning" in question_lower:
            print("\n========== PAGE 1 DIAGNOSTIC ==========")
            print("QUESTION:", question)

            matching_page_found = False

            for rank, chunk in enumerate(reranked, start=1):
                source = str(chunk.get("source", ""))
                page = str(chunk.get("page_number", "")).strip()

                if (
                    "IntelliSearch_Test_Employee_Handbook" in source
                    and page == "1"
                ):
                    matching_page_found = True
                    print(f"\nRank: {rank}")
                    print("Source:", source)
                    print("Page:", page)
                    print("Full chunk text:")
                    print(chunk.get("text", ""))

            if not matching_page_found:
                print("Employee Handbook Page 1 was not in the reranked results.")

            print("======================================\n")

        # STEP 3: Generate answer
        answer = generate_answer(
            question,
            reranked
        )

        print("\nGENERATED ANSWER:")
        print(answer)

        # STEP 4: Evaluate
        evaluation = evaluate_answer(
            answer,
            test_case
        )

        behavior_scores.append(int(evaluation["behavior_pass"]))
        fact_scores.append(int(evaluation["facts_pass"]))
        exact_match_scores.append(int(evaluation["exact_citation_match"]))

        total_matched += evaluation["total_matched_citations"]
        total_actual += evaluation["total_actual_citations"]
        total_expected += evaluation["total_expected_citations"]

        print("\nEVALUATION:")
        print(
            "Expected behaviour:",
            "PASS" if evaluation["behavior_pass"] else "FAIL"
        )
        print(
            "Expected facts:",
            "PASS" if evaluation["facts_pass"] else "FAIL"
        )
        print(
            "Citation precision:",
            f"{evaluation['citation_precision'] * 100:.2f}%"
        )
        print(
            "Citation recall:",
            f"{evaluation['citation_recall'] * 100:.2f}%"
        )
        print(
            "Citation F1:",
            f"{evaluation['citation_f1'] * 100:.2f}%"
        )
        print(
            "Exact citation match:",
            "PASS" if evaluation["exact_citation_match"] else "FAIL"
        )

        print("\nExpected citations:")
        for citation in evaluation["expected_citations"]:
            print("  ", citation)

        print("\nActual citations:")
        for citation in evaluation["actual_citations"]:
            print("  ", citation)

        if evaluation["missing_citations"]:
            print("\nMissing citations:")
            for citation in evaluation["missing_citations"]:
                print("  ", citation)

        if evaluation["unexpected_citations"]:
            print("\nUnexpected citations:")
            for citation in evaluation["unexpected_citations"]:
                print("  ", citation)

        results.append({
            "question": question,
            "expected_behavior": test_case.get(
                "expected_behavior", "direct"
            ),
            "answer": answer,
            **evaluation
        })

    # Overall micro-averaged citation metrics.
    if total_actual:
        overall_precision = total_matched / total_actual
    else:
        overall_precision = 1.0 if total_expected == 0 else 0.0

    if total_expected:
        overall_recall = total_matched / total_expected
    else:
        overall_recall = 1.0 if total_actual == 0 else 0.0

    if overall_precision + overall_recall:
        overall_f1 = (
            2 * overall_precision * overall_recall
            / (overall_precision + overall_recall)
        )
    else:
        overall_f1 = 0.0

    total = len(test_cases)

    summary = {
        "total_questions": total,
        "behavior_accuracy": percentage(behavior_scores),
        "answer_fact_accuracy": percentage(fact_scores),
        "citation_precision": round(overall_precision * 100, 2),
        "citation_recall": round(overall_recall * 100, 2),
        "citation_f1": round(overall_f1 * 100, 2),
        "exact_citation_match_accuracy": percentage(exact_match_scores),
        "citation_totals": {
            "expected": total_expected,
            "actual": total_actual,
            "matched": total_matched
        },
        "results": results
    }

    # Save JSON report.
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("FINAL ANSWER EVALUATION SUMMARY")
    print("=" * 65)
    print("Total questions:", total)
    print("Behaviour accuracy:", summary["behavior_accuracy"], "%")
    print("Answer fact accuracy:", summary["answer_fact_accuracy"], "%")
    print("Citation precision:", summary["citation_precision"], "%")
    print("Citation recall:", summary["citation_recall"], "%")
    print("Citation F1:", summary["citation_f1"], "%")
    print(
        "Exact citation match accuracy:",
        summary["exact_citation_match_accuracy"],
        "%"
    )
    print("\nReport saved to:", REPORT_FILE)
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
