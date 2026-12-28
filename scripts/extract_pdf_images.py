from pathlib import Path

import pymupdf

project_root = Path(__file__).resolve().parents[1]

pdf_path = project_root / "data" / "raw" / "ai_engineering.pdf"

output_dir = project_root / "data" / "processed" / "extracted_images"
output_dir.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(pdf_path)

total_images = 0

for page_number, page in enumerate(doc, start=1):
    blocks = page.get_text("dict")["blocks"]

    image_blocks = [block for block in blocks if block["type"] == 1]

    for image_number, block in enumerate(image_blocks, start=1):
        image_bytes = block["image"]
        image_extension = block["ext"]

        output_path = output_dir / (
            f"page_{page_number:03d}_image_{image_number:02d}.{image_extension}"
        )

        output_path.write_bytes(image_bytes)

        total_images += 1

        print(
            f"Page {page_number}: "
            f"Image {image_number} - "
            f"{block['width']}x{block['height']} - "
            f"Saved: {output_path.name}"
        )

doc.close()

print(f"\nTotal extracted images: {total_images}")
print(f"Output directory: {output_dir}")
