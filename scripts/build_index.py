import json
from pathlib import Path

import yaml

from bookqa.indexing.embedder import create_embedding_model
from bookqa.indexing.vector_store import create_vector_store, index_chunks


def main() -> None:
    """Build the local book search index."""

    project_root = Path(__file__).resolve().parents[1]

    with (project_root / "configs/embedding.yaml").open(encoding="utf-8") as file:
        embedding_config = yaml.safe_load(file)

    with (project_root / "configs/index.yaml").open(encoding="utf-8") as file:
        index_config = yaml.safe_load(file)

    chunks_path = project_root / index_config["chunks_path"]

    with chunks_path.open(encoding="utf-8") as file:
        chunks = json.load(file)

    embedding_model = create_embedding_model(**embedding_config)

    vector_store = create_vector_store(
        embedding_model=embedding_model,
        persist_directory=project_root / index_config["persist_directory"],
        collection_name=index_config["collection_name"],
    )

    print(f"Indexing {len(chunks)} chunks...")

    ids = index_chunks(vector_store, chunks)

    stored_count = len(vector_store.get(include=[])["ids"])

    print(f"Indexed chunks: {len(ids)}")
    print(f"Stored documents: {stored_count}")
    print("Index created successfully.")


if __name__ == "__main__":
    main()
