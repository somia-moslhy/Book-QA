import json
from pathlib import Path

import yaml

from bookqa.indexing.embedder import create_embedding_model
from bookqa.indexing.vector_store import create_vector_store
from bookqa.retrieval.hybrid import HybridRetriever


def main() -> None:
    """Search the indexed book using a natural language query."""

    project_root = Path(__file__).resolve().parents[1]

    with (project_root / "configs/embedding.yaml").open(encoding="utf-8") as file:
        embedding_config = yaml.safe_load(file)

    with (project_root / "configs/index.yaml").open(encoding="utf-8") as file:
        index_config = yaml.safe_load(file)

    embedding_model = create_embedding_model(**embedding_config)

    vector_store = create_vector_store(
        embedding_model=embedding_model,
        persist_directory=project_root / index_config["persist_directory"],
        collection_name=index_config["collection_name"],
    )

    query = input("Enter your question: ")

    chunks = json.loads((project_root / index_config["chunks_path"]).read_text(encoding="utf-8"))
    retriever = HybridRetriever(
        vector_store,
        chunks,
        semantic_k=8,
        bm25_k=8,
    )
    results = retriever.retrieve(query)[:5]

    print(f"\nQuestion: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for rank, result in enumerate(results, start=1):
        document = result.document
        print(f"\n--- Result {rank} ---")
        print(f"Page: {document.metadata['page_number']}")
        print(f"Chunk ID: {document.metadata['chunk_id']}")
        print(f"Semantic distance: {result.semantic_distance}")
        print(f"Semantic relevance: {result.semantic_relevance}")
        print(f"BM25 score: {result.bm25_score}")
        print(f"BM25 query coverage: {result.bm25_query_coverage}")
        print(f"RRF score: {result.rrf_score:.4f}")
        print(f"Matched by: {', '.join(result.matched_by)}")
        print(f"Text: {document.page_content[:350]}")


if __name__ == "__main__":
    main()
