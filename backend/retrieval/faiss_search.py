import argparse
import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.ingestion.pdf_loader import extract_text_from_pdf
from backend.ingestion.text_chunker import create_chunks
from backend.embeddings.embedder import generate_embeddings
from backend.generation.llm import generate_answer
from backend.retrieval.bm25_search import build_bm25_index, search_bm25
from backend.reranking.reranker import load_reranker, rerank_results


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "all-MiniLM-L6-v2"

DOCUMENTS_PATH = Path("data/documents")
STORE_PATH = Path("data/vector_store")

INDEX_PATH = STORE_PATH / "faiss.index"
METADATA_PATH = STORE_PATH / "metadata.json"

# This is the single source of truth for retrieval settings.
# The FastAPI application and evaluation script import these values.
CANDIDATE_K = 30
HYBRID_TOP_K = 20
RERANK_TOP_K = 10
RRF_K = 60


# ==========================================
# FAISS INDEX CREATION
# ==========================================

def build_faiss_index(embedded_chunks):
    """Create and save a normalized FAISS index and its metadata."""

    if not embedded_chunks:
        raise ValueError("No embedded chunks provided")

    STORE_PATH.mkdir(parents=True, exist_ok=True)

    vectors = np.asarray(
        [chunk["embedding"] for chunk in embedded_chunks],
        dtype=np.float32,
    )

    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array")

    # Guarantee normalized document vectors.
    # With IndexFlatIP, normalized vectors make inner product equivalent
    # to cosine similarity.
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    faiss.write_index(index, str(INDEX_PATH))

    metadata = []
    for chunk in embedded_chunks:
        metadata.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "source": chunk["metadata"]["source"],
            "page_number": chunk["metadata"]["page_number"],
            "sha256": chunk["metadata"].get("sha256"),
        })

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("FAISS index created and saved successfully!")
    return index, metadata


# ==========================================
# LOAD EXISTING FAISS INDEX
# ==========================================

def load_faiss_index():
    """Load an existing FAISS index and its metadata."""

    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("FAISS index or metadata file not found")

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata have different numbers "
            "of entries. Rebuild the index."
        )

    print("Existing FAISS index loaded successfully!")
    return index, metadata


# ==========================================
# FAISS SEMANTIC SEARCH
# ==========================================

def search_faiss(query, index, metadata, model, top_k=3):
    """Search document chunks using semantic similarity."""

    if not isinstance(query, str) or not query.strip():
        return []

    if top_k <= 0 or index.ntotal == 0:
        return []

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)

    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal),
    )

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        result = metadata[idx].copy()
        result["similarity_score"] = float(score)
        results.append(result)

    return results


# ==========================================
# UNIQUE CHUNK IDENTIFIER
# ==========================================

def get_chunk_key(result):
    """
    Create a unique key for a chunk.

    chunk_id alone may not be unique across different PDFs, so the
    source and page are included as well.
    """

    return (
        result["source"],
        result["page_number"],
        result["chunk_id"],
    )


# ==========================================
# QUERY-AWARE SOURCE MATCHING
# ==========================================

def apply_source_name_boost(query, results):
    """
    Slightly promote chunks when the user explicitly names a document's
    distinctive source-name term (for example, "Cedarline").

    This is a ranking hint only: it never filters out other documents,
so cross-document conflict detection remains possible.
    """

    generic_terms = {
        "test", "policy", "handbook", "employee", "employees",
        "intellisearch", "document", "documents", "pdf", "analytics",
    }

    query_terms = {
        term.lower()
        for term in re.findall(r"[a-zA-Z0-9]+", query)
    }

    for result in results:
        source = str(result.get("source", ""))
        source_terms = {
            term.lower()
            for term in re.findall(r"[a-zA-Z0-9]+", Path(source).stem)
            if len(term) >= 4 and term.lower() not in generic_terms
        }

        matched_terms = query_terms.intersection(source_terms)
        result["source_name_match"] = bool(matched_terms)
        result["source_name_match_terms"] = sorted(matched_terms)

    # Explicit source-name matches take precedence, while the cross-encoder
    # score continues to order results within matched and unmatched groups.
    return sorted(
        results,
        key=lambda item: (
            bool(item.get("source_name_match")),
            float(
                item.get("rerank_score")
                if item.get("rerank_score") is not None
                else float("-inf")
            ),
        ),
        reverse=True,
    )


# ==========================================
# HYBRID SEARCH: FAISS + BM25 + RRF
# ==========================================

def hybrid_search(
    query,
    index,
    metadata,
    model,
    bm25,
    top_k=3,
    candidate_k=CANDIDATE_K,
    rrf_k=RRF_K,
):
    """Combine FAISS and BM25 results using Reciprocal Rank Fusion."""

    if not isinstance(query, str) or not query.strip():
        return []

    if top_k <= 0 or candidate_k <= 0:
        return []

    # Step 1: FAISS semantic retrieval.
    faiss_results = search_faiss(
        query,
        index,
        metadata,
        model,
        top_k=candidate_k,
    )

    # Step 2: BM25 keyword retrieval.
    bm25_results = search_bm25(
        query,
        bm25,
        metadata,
        top_k=candidate_k,
    )

    combined = {}

    # Step 3: Add FAISS ranks.
    for rank, result in enumerate(faiss_results, start=1):
        chunk_key = get_chunk_key(result)
        combined[chunk_key] = {
            **result,
            "faiss_score": result["similarity_score"],
            "bm25_score": None,
            "rrf_score": 1 / (rrf_k + rank),
        }

    # Step 4: Add BM25 ranks and their RRF contribution.
    for rank, result in enumerate(bm25_results, start=1):
        chunk_key = get_chunk_key(result)

        if chunk_key not in combined:
            combined[chunk_key] = {
                **result,
                "faiss_score": None,
                "bm25_score": result["bm25_score"],
                "rrf_score": 0.0,
            }
        else:
            combined[chunk_key]["bm25_score"] = result["bm25_score"]

        combined[chunk_key]["rrf_score"] += 1 / (rrf_k + rank)

    # Step 5: Sort by combined RRF score.
    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return ranked_results[:top_k]


# ==========================================
# CREATE NEW FAISS INDEX FROM ALL PDFS
# ==========================================

def create_new_index():
    """
    Process every PDF in data/documents.

    - Calculates SHA-256 hashes.
    - Skips exact duplicate PDFs.
    - Assigns globally unique chunk IDs.
    - Stores each document's hash in chunk metadata.
    - Builds one combined FAISS index.
    """

    if not DOCUMENTS_PATH.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {DOCUMENTS_PATH}"
        )

    pdf_files = sorted(DOCUMENTS_PATH.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF documents found in: {DOCUMENTS_PATH}"
        )

    all_embedded_chunks = []
    seen_hashes = set()
    indexed_pdf_count = 0
    duplicate_pdf_count = 0
    next_chunk_id = 0

    for pdf_path in pdf_files:
        document_hash = hashlib.sha256(
            pdf_path.read_bytes()
        ).hexdigest()

        if document_hash in seen_hashes:
            print(f"Skipping duplicate PDF: {pdf_path.name}")
            duplicate_pdf_count += 1
            continue

        seen_hashes.add(document_hash)

        print("\n" + "=" * 60)
        print(f"Processing PDF: {pdf_path.name}")
        print("=" * 60)

        pages = extract_text_from_pdf(str(pdf_path))
        if not pages:
            print(f"No extractable pages found: {pdf_path.name}")
            continue

        chunks = create_chunks(
            pages,
            chunk_size=500,
            overlap=100,
        )
        if not chunks:
            print(f"No text chunks generated: {pdf_path.name}")
            continue

        for chunk in chunks:
            chunk["chunk_id"] = next_chunk_id
            next_chunk_id += 1
            chunk["metadata"]["source"] = pdf_path.name
            chunk["metadata"]["sha256"] = document_hash

        print("Chunks created:", len(chunks))
        print("Generating embeddings...")

        embedded_chunks = generate_embeddings(chunks)
        all_embedded_chunks.extend(embedded_chunks)
        indexed_pdf_count += 1

    if not all_embedded_chunks:
        raise ValueError(
            "No text chunks were generated from the PDF documents."
        )

    print("\n" + "=" * 60)
    print("MULTI-PDF INDEXING SUMMARY")
    print("=" * 60)
    print("Unique PDFs indexed:", indexed_pdf_count)
    print("Duplicate PDFs skipped:", duplicate_pdf_count)
    print("Total chunks indexed:", len(all_embedded_chunks))
    print("\nBuilding combined FAISS index...")

    return build_faiss_index(all_embedded_chunks)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main(rebuild=False):
    # Step 1: Load or create FAISS index.
    if (
        rebuild
        or not INDEX_PATH.exists()
        or not METADATA_PATH.exists()
    ):
        print("\nCreating a new FAISS index...")
        index, metadata = create_new_index()
    else:
        print("\nLoading saved FAISS index...")
        index, metadata = load_faiss_index()

    # Step 2: Load embedding model.
    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # Step 3: Build BM25 keyword index.
    print("\nBuilding BM25 keyword index...")
    bm25 = build_bm25_index(metadata)
    print("BM25 index created successfully!")

    # Step 4: Load Cross-Encoder reranker.
    print("\nLoading cross-encoder reranking model...")
    reranker = load_reranker()

    # Step 5: Interactive question-answering loop.
    print("\n========== INTELLISEARCH ==========")
    print("FAISS + BM25 + RRF + Cross-Encoder")
    print("Ask questions about your documents.")
    print("Type 'exit' to quit.")
    print("===================================")

    while True:
        query = input("\nEnter your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("\nExiting IntelliSearch. Goodbye!")
            break

        if not query:
            print("Please enter a valid question.")
            continue

        # Step 6: Hybrid retrieval.
        print("\nSearching documents using FAISS + BM25...")
        results = hybrid_search(
            query,
            index,
            metadata,
            model,
            bm25,
            top_k=HYBRID_TOP_K,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
        )

        if not results:
            print("\nNo relevant document chunks found.")
            continue

        print("Hybrid search retrieved", len(results), "chunks.")

        # Step 7: Cross-Encoder reranking.
        print("\nReranking retrieved chunks...")
        results = rerank_results(
            query,
            results,
            reranker,
            top_k=RERANK_TOP_K,
        )
        results = apply_source_name_boost(query, results)
        print("Reranking and source-aware ordering completed.")

        # Step 8: Generate answer.
        print("\nGenerating answer...")
        answer = generate_answer(query, results)

        print("\n========== INTELLISEARCH ANSWER ==========")
        print(answer)

        # Step 9: Display reranked sources.
        print("\n========== RERANKED SOURCES ==========")
        for result in results:
            print(f"\nSource: {result['source']}")
            print(f"Page: {result['page_number']}")
            print("FAISS Score:", result.get("faiss_score"))
            print("BM25 Score:", result.get("bm25_score"))
            print("RRF Score:", round(result.get("rrf_score", 0), 6))
            print(
                "Cross-Encoder Score:",
                round(result.get("rerank_score", 0), 4),
            )
            print("Content:", result["text"])


# ==========================================
# COMMAND LINE ARGUMENTS
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="IntelliSearch Hybrid RAG Application"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild FAISS index from all PDFs in data/documents",
    )
    args = parser.parse_args()
    main(rebuild=args.rebuild)
