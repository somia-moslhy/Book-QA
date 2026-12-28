from pathlib import Path

import numpy as np
import yaml

from bookqa.indexing.embedder import create_embedding_model


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    config_path = project_root / "configs/embedding.yaml"

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model = create_embedding_model(**config)

    texts = [
        "Machine learning models learn from data.",
        "Artificial intelligence systems recognize patterns.",
        "Football players train for competitions.",
    ]

    vectors = np.asarray(model.embed_documents(texts))

    print(f"Number of vectors: {len(vectors)}")
    print(f"Embedding shape: {vectors.shape}")
    print(f"First 5 values: {vectors[0][:5]}")

    query = "How do AI models learn?"

    query_vector = np.asarray(model.embed_query(query))

    scores = vectors @ query_vector

    print("\nSimilarity scores:")

    for text, score in zip(texts, scores, strict=True):
        print(f"{score:.4f} | {text}")


if __name__ == "__main__":
    main()
