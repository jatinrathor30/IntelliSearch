
import re
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.
    Example: "Learning Allowance INR 20,000"
    becomes ["learning", "allowance", "inr", "20", "000"]
    """
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index(metadata: list[dict]):
    """
    Build a BM25 index using the text of all document chunks.
    """

    if not metadata:
        raise ValueError("No document chunks provided")

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in metadata
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25


def search_bm25(
    query: str,
    bm25,
    metadata: list[dict],
    top_k: int = 3
) -> list[dict]:
    """
    Search document chunks using BM25 keyword relevance.
    """

    if not query.strip() or not metadata:
        return []

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    # Get indices of the highest-scoring chunks
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda idx: scores[idx],
        reverse=True
    )

    results = []

    for idx in ranked_indices[:top_k]:

        result = metadata[idx].copy()
        result["bm25_score"] = float(scores[idx])

        results.append(result)

    return results
