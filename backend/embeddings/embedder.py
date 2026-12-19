
from sentence_transformers import SentenceTransformer
from backend.ingestion.pdf_loader import extract_text_from_pdf
from backend.ingestion.text_chunker import create_chunks


MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """
    Convert text chunks into numerical vectors.
    """

    if not chunks:
        return []

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    texts = [chunk["text"] for chunk in chunks]

    print("Generating embeddings...")

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embedded_chunks = []

    for chunk, vector in zip(chunks, vectors):
        embedded_chunks.append({
            **chunk,
            "embedding": vector
        })

    return embedded_chunks


if __name__ == "__main__":

    pdf_file = "data/documents/company_policy.pdf"

    pages = extract_text_from_pdf(pdf_file)

    chunks = create_chunks(
        pages,
        chunk_size=500,
        overlap=100
    )

    embedded_chunks = generate_embeddings(chunks)

    print("\nEmbedding generation completed!")

    print("Total chunks:", len(embedded_chunks))

    print(
        "Embedding dimensions:",
        embedded_chunks[0]["embedding"].shape[0]
    )

    print(
        "First embedding:",
        embedded_chunks[0]["embedding"][:10]
    )
