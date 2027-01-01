from typing import Literal
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from bookqa.rag.pipeline import BookQAPipeline
from bookqa.retrieval.hybrid import RetrievalResult


class FakeRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results

    def retrieve(self, query: str) -> list[RetrievalResult]:
        return self.results


def _result(
    chunk_id: str,
    *,
    semantic_distance: float | None = None,
    semantic_relevance: float | None = None,
    bm25_score: float | None = None,
    bm25_query_coverage: float | None = None,
    matched_by: tuple[Literal["semantic", "bm25"], ...] = (),
) -> RetrievalResult:
    document = Document(
        page_content="RAG gives the model external knowledge. Finetuning changes model weights.",
        metadata={"chunk_id": chunk_id, "page_number": 341},
    )
    return RetrievalResult(
        document=document,
        semantic_distance=semantic_distance,
        semantic_relevance=semantic_relevance,
        bm25_score=bm25_score,
        bm25_query_coverage=bm25_query_coverage,
        rrf_score=0.02,
        matched_by=matched_by,
    )


def test_pipeline_answers_from_semantically_relevant_context() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever(
            [_result("page_0341_chunk_003", semantic_distance=0.24, semantic_relevance=0.76)]
        ),
        chat_model=FakeListChatModel(
            responses=[
                "RAG supplies external knowledge; finetuning adjusts weights. Sources: page 341."
            ]
        ),
        minimum_retrieval_results=1,
    )

    result = pipeline.answer("What is the difference?")

    assert "RAG" in result.answer
    assert result.sources == [{"page_number": 341, "chunk_id": "page_0341_chunk_003"}]
    assert result.retrieved_chunks[0]["semantic_distance"] == 0.24
    assert result.retrieved_chunks[0]["semantic_relevance"] == 0.76


def test_pipeline_accepts_bm25_only_match() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever(
            [
                _result(
                    "page_0341_chunk_003",
                    bm25_score=1.2,
                    bm25_query_coverage=1.0,
                    matched_by=("bm25",),
                )
            ]
        ),
        chat_model=FakeListChatModel(responses=["Grounded lexical answer."]),
        minimum_retrieval_results=1,
    )

    result = pipeline.answer("RAG")

    assert result.answer == "Grounded lexical answer."
    assert result.sources == [{"page_number": 341, "chunk_id": "page_0341_chunk_003"}]


def test_pipeline_refuses_irrelevant_semantic_results() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever(
            [
                _result(
                    "page_0100_chunk_001",
                    semantic_distance=0.8,
                    semantic_relevance=0.2,
                    matched_by=("semantic",),
                )
            ]
        ),
        chat_model=FakeListChatModel(responses=["This should not be used"]),
        minimum_retrieval_results=1,
    )

    result = pipeline.answer("Explain RAG?")

    assert "does not contain enough relevant information" in result.answer
    assert result.sources == []


def test_pipeline_requires_minimum_number_of_relevant_results() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever(
            [
                _result(
                    "page_0341_chunk_001",
                    bm25_score=1.2,
                    bm25_query_coverage=1.0,
                    matched_by=("bm25",),
                ),
                _result(
                    "page_0100_chunk_001",
                    semantic_distance=0.9,
                    semantic_relevance=0.1,
                    matched_by=("semantic",),
                ),
            ]
        ),
        chat_model=FakeListChatModel(responses=["This should not be used"]),
        minimum_retrieval_results=2,
    )

    result = pipeline.answer("RAG")

    assert "does not contain enough relevant information" in result.answer


def test_pipeline_rejects_weak_bm25_only_match() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever(
            [
                _result(
                    "page_0341_chunk_001",
                    bm25_score=0.2,
                    bm25_query_coverage=0.25,
                    matched_by=("bm25",),
                )
            ]
        ),
        chat_model=FakeListChatModel(responses=["This should not be used"]),
        minimum_retrieval_results=1,
    )

    result = pipeline.answer("RAG fine tuning method")

    assert "does not contain enough relevant information" in result.answer


def test_pipeline_returns_text_without_reasoning_blocks() -> None:
    chat_model = Mock()
    chat_model.invoke.return_value = AIMessage(
        content=[
            {"type": "reasoning", "text": "private reasoning"},
            {"type": "text", "text": "Final grounded answer."},
        ]
    )
    pipeline = BookQAPipeline(
        retriever=FakeRetriever([_result("page_0341_chunk_001", semantic_relevance=0.8)]),
        chat_model=chat_model,
        minimum_retrieval_results=1,
    )

    result = pipeline.answer("RAG?")

    assert result.answer == "Final grounded answer."


def test_pipeline_fails_explicitly_on_empty_model_response() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever([_result("page_0341_chunk_001", semantic_relevance=0.8)]),
        chat_model=FakeListChatModel(responses=[""]),
        minimum_retrieval_results=1,
    )

    try:
        pipeline.answer("RAG?")
    except RuntimeError as exc:
        assert "empty final answer" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError")


def test_pipeline_rejects_empty_question() -> None:
    pipeline = BookQAPipeline(
        retriever=FakeRetriever([]),
        chat_model=FakeListChatModel(responses=["unused"]),
    )

    try:
        pipeline.answer("  ")
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
