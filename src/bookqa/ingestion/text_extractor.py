from pathlib import Path

import pymupdf


def extract_book_text(pdf_path: str | Path) -> list[dict[str, str | int]]:
    """Extract text and page numbers from a PDF document."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            pages.append(
                {
                    "page_number": page_number,
                    "text": page.get_text("text").strip(),
                }
            )

    return pages
