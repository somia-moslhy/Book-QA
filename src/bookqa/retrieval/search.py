from langchain_chroma import Chroma
from langchain_core.documents import Document


def search_chunks(
    vector_store: Chroma,
    query: str,
    k: int = 5,
    max_distance: float | None = None,
) -> list[tuple[Document, float]]:
    """Retrieve chunks with raw Chroma cosine distances (lower is better)."""

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if k <= 0:
        raise ValueError("k must be positive")

    results = vector_store.similarity_search_with_score(
        query=query.strip(),
        k=k,
    )

    if max_distance is not None:
        results = [
            (document, distance) for document, distance in results if distance <= max_distance
        ]

    return results
