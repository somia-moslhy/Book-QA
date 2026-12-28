from langchain_core.documents import Document

from bookqa.retrieval.hybrid import HybridRetriever


class FakeVectorStore:
    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self.results = results

    def similarity_search_with_score(
        self,
        query: str,
        k: int,
    ) -> list[tuple[Document, float]]:
        del query
        return self.results[:k]


def _chunk(chunk_id: str, text: str) -> dict[str, str | int]:
    return {
        "chunk_id": chunk_id,
        "parent_id": chunk_id.rsplit("_chunk_", maxsplit=1)[0],
        "page_number": 10,
        "text": text,
    }


def _document(chunk: dict[str, str | int]) -> Document:
    return Document(
        page_content=str(chunk["text"]),
        metadata={
            "chunk_id": str(chunk["chunk_id"]),
            "parent_id": str(chunk["parent_id"]),
            "page_number": int(chunk["page_number"]),
        },
    )


def test_hybrid_retriever_returns_semantic_only_scores() -> None:
    chunk = _chunk("page_0010_chunk_001", "A conceptual explanation without query terms.")
    retriever = HybridRetriever(
        vector_store=FakeVectorStore([(_document(chunk), 0.24)]),
        chunks=[chunk],
    )

    [result] = retriever.retrieve("unmatched")

    assert result.semantic_distance == 0.24
    assert result.semantic_relevance == 0.76
    assert result.bm25_score is None
    assert result.bm25_query_coverage is None
    assert result.rrf_score > 0
    assert result.matched_by == ("semantic",)


def test_hybrid_retriever_returns_bm25_only_without_fake_semantic_score() -> None:
    chunk = _chunk("page_0010_chunk_001", "RAG gives a model external knowledge.")
    retriever = HybridRetriever(
        vector_store=FakeVectorStore([]),
        chunks=[chunk],
    )

    [result] = retriever.retrieve("RAG")

    assert result.semantic_distance is None
    assert result.semantic_relevance is None
    assert result.bm25_score is not None
    assert result.bm25_query_coverage == 1.0
    assert result.rrf_score > 0
    assert result.matched_by == ("bm25",)


def test_hybrid_retriever_combines_scores_when_both_match() -> None:
    chunk = _chunk("page_0010_chunk_001", "RAG gives a model external knowledge.")
    retriever = HybridRetriever(
        vector_store=FakeVectorStore([(_document(chunk), 0.2)]),
        chunks=[chunk],
    )

    [result] = retriever.retrieve("RAG")

    assert result.semantic_distance == 0.2
    assert result.semantic_relevance == 0.8
    assert result.bm25_score is not None
    assert result.bm25_query_coverage == 1.0
    assert result.rrf_score == 2 / 61
    assert result.matched_by == ("semantic", "bm25")


def test_bm25_document_length_counts_repeated_terms() -> None:
    chunk = _chunk("page_0010_chunk_001", "RAG RAG external knowledge")
    retriever = HybridRetriever(vector_store=FakeVectorStore([]), chunks=[chunk])

    assert retriever._document_lengths == [4]


def test_bm25_ignores_queries_with_only_stop_words() -> None:
    chunk = _chunk("page_0010_chunk_001", "What is the difference between them?")
    retriever = HybridRetriever(vector_store=FakeVectorStore([]), chunks=[chunk])

    assert retriever.retrieve("what is the") == []
