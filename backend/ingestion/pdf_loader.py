
from pathlib import Path
import pymupdf


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text from a PDF page by page.

    Returns a list of dictionaries containing:
    - page_number
    - text
    - source
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    extracted_pages = []

    with pymupdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            extracted_pages.append({
                "page_number": page_number,
                "text": text,
                "source": pdf_path.name
            })

    return extracted_pages


if __name__ == "__main__":

    pdf_file = "data/documents/company_policy.pdf"

    pages = extract_text_from_pdf(pdf_file)

    print(f"Total pages extracted: {len(pages)}")

    for page in pages:
        print(f"\n--- Page {page['page_number']} ---")
        print(page["text"][:500])
