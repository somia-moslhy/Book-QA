import json
from pathlib import Path

from bookqa.ingestion.text_extractor import extract_book_text


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    pdf_path = project_root / "data/raw/ai_engineering.pdf"
    output_path = project_root / "data/processed/pages_text.json"

    pages = extract_book_text(pdf_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(pages, file, indent=4, ensure_ascii=False)

    print(f"Total pages: {len(pages)}")
    print(f"Pages with text: {sum(bool(p['text']) for p in pages)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
