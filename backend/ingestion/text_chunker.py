
def create_chunks(
    extracted_pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    all_chunks = []

    for page in extracted_pages:

        text = page["text"]
        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:
                all_chunks.append({
                    "chunk_id": len(all_chunks),
                    "text": chunk_text,
                    "metadata": {
                        "source": page["source"],
                        "page_number": page["page_number"]
                    }
                })

            if end == len(text):
                break

            start += chunk_size - overlap

    return all_chunks


if __name__ == "__main__":

    from pdf_loader import extract_text_from_pdf

    pdf_file = "data/documents/company_policy.pdf"

    pages = extract_text_from_pdf(pdf_file)

    chunks = create_chunks(
        pages,
        chunk_size=500,
        overlap=100
    )

    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))

    for chunk in chunks[:3]:
        print("\n-------------------------")
        print("Chunk ID:", chunk["chunk_id"])
        print("Source:", chunk["metadata"]["source"])
        print("Page:", chunk["metadata"]["page_number"])
        print("Text:", chunk["text"])
