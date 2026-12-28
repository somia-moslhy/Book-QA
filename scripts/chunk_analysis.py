import json
from pathlib import Path

import yaml
from transformers import AutoTokenizer


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    chunks_path = project_root / "data/processed/chunks_recursive.json"
    config_path = project_root / "configs/embedding.yaml"

    with chunks_path.open(encoding="utf-8") as file:
        chunks = json.load(file)

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        local_files_only=True,
    )

    token_counts = []

    for chunk in chunks:
        tokens = tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            truncation=False,
        )

        token_counts.append(len(tokens))

    max_tokens = 512

    oversized_chunks = sum(count > max_tokens for count in token_counts)

    print(f"Total chunks: {len(chunks)}")
    print(f"Minimum tokens: {min(token_counts)}")
    print(f"Maximum tokens: {max(token_counts)}")
    print(f"Average tokens: {sum(token_counts) / len(token_counts):.2f}")
    print(f"Oversized chunks: {oversized_chunks}")


if __name__ == "__main__":
    main()
