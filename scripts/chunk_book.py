import json
from pathlib import Path

from bookqa.indexing.recursive_chunker import chunk_pages_recursive


def main() -> None:
    """Run the book chunking pipeline."""

    project_root = Path(__file__).resolve().parents[1]

    input_path = project_root / "data/processed/pages_text.json"
    output_path = project_root / "data/processed/chunks_recursive.json"

    with input_path.open(encoding="utf-8") as file:
        pages = json.load(file)

    chunks = chunk_pages_recursive(
        pages,
        chunk_size=1000,
        overlap=150,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
