
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker():
    """
    Load the cross-encoder model.
    """

    print("Loading cross-encoder reranking model...")

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu"
    )

    print("Cross-encoder loaded successfully!")

    return model



def rerank_results(
    query: str,
    retrieved_chunks: list[dict],
    model,
    top_k: int = 3
) -> list[dict]:
    """
    Rerank retrieved chunks using question-passage relevance.
    """

    if not isinstance(query, str) or not query.strip():
        return []

    if not retrieved_chunks:
        return []

    if top_k <= 0:
        return []

    # Create question-passage pairs
    pairs = [
        (query, chunk["text"])
        for chunk in retrieved_chunks
    ]

    # Predict relevance scores
    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    # Attach scores to retrieved chunks
    reranked_results = []

    for chunk, score in zip(retrieved_chunks, scores):

        result = chunk.copy()
        result["rerank_score"] = float(score)

        reranked_results.append(result)

    # Sort by relevance score
    reranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]
