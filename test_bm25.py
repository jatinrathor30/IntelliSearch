from backend.retrieval.faiss_search import (
    build_faiss_index,
    search_faiss
)
from backend.ingestion.pdf_loader import extract_text_from_pdf
from backend.ingestion.text_chunker import create_chunks

from backend.retrieval.bm25_search import (
    build_bm25_index,
    search_bm25
)

# Step 1: Extract PDF
pages = extract_text_from_pdf(
    "data/documents/company_policy.pdf"
)

# Step 2: Create chunks
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=100
)

# Step 3: Prepare metadata
metadata = []

for chunk in chunks:
    metadata.append({
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "source": chunk["metadata"]["source"],
        "page_number": chunk["metadata"]["page_number"]
    })

# Step 4: Build BM25 index
bm25 = build_bm25_index(metadata)

# Step 5: Search
query = "What is the maximum learning allowance?"

results = search_bm25(
    query,
    bm25,
    metadata,
    top_k=3
)

# Step 6: Display results
print("\n========== BM25 SEARCH RESULTS ==========")

for result in results:
    print("\nSource:", result["source"])
    print("Page:", result["page_number"])
    print("BM25 Score:", round(result["bm25_score"], 4))
    print("Content:", result["text"][:300])
