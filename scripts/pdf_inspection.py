from pathlib import Path

import pymupdf

# Locate the project directory
project_root = Path(__file__).resolve().parents[1]

# Open the PDF
pdf_path = project_root / "data" / "raw" / "ai_engineering.pdf"

doc = pymupdf.open(pdf_path)

print(f"PDF: {pdf_path.name}")
print(f"Total pages: {doc.page_count}")

# Inspect the first 5 pages
pages_to_inspect = min(5, doc.page_count)

for page_number in range(pages_to_inspect):
    page = doc[page_number]

    # Extract text
    text = page.get_text("text").strip()

    # Inspect page content blocks
    blocks = page.get_text("dict")["blocks"]

    text_blocks = [block for block in blocks if block["type"] == 0]

    image_blocks = [block for block in blocks if block["type"] == 1]

    print(f"\n{'=' * 50}")
    print(f"PAGE {page_number + 1}")
    print(f"{'=' * 50}")

    print(f"Extracted characters: {len(text)}")
    print(f"Text blocks: {len(text_blocks)}")
    print(f"Image blocks: {len(image_blocks)}")

    print("\nText preview:")
    print(text[:500] if text else "No extractable text")

doc.close()
