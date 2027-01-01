from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings


def create_vector_store(
    embedding_model: Embeddings,
    persist_directory: Path,
    collection_name: str,
) -> Chroma:
    """Initialize a persistent Chroma vector store."""

    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(persist_directory),
        collection_metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    vector_store: Chroma,
    chunks: list[dict[str, str | int]],
) -> list[str]:
    """Embed and store book chunks with their source metadata."""

    texts = [str(chunk["text"]) for chunk in chunks]

    ids = [str(chunk["chunk_id"]) for chunk in chunks]

    metadatas = [
        {
            "chunk_id": str(chunk["chunk_id"]),
            "parent_id": str(chunk["parent_id"]),
            "page_number": int(chunk["page_number"]),
        }
        for chunk in chunks
    ]

    return vector_store.add_texts(
        texts=texts,
        metadatas=metadatas,
        ids=ids,
    )
