from dataclasses import dataclass
from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel

from bookqa.rag.context import build_context
from bookqa.rag.prompts import GROUNDING_PROMPT
from bookqa.retrieval.hybrid import RetrievalResult


class Retriever(Protocol):
    def retrieve(self, query: str) -> list[RetrievalResult]:
        """Retrieve documents and their independent retrieval scores."""


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: list[dict[str, str | int]]
    retrieved_chunks: list[dict[str, object]]


class BookQAPipeline:
    """Orchestrate retrieval and grounded answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        chat_model: BaseChatModel,
        max_context_characters: int = 8_000,
        minimum_retrieval_results: int = 2,
        min_semantic_relevance: float = 0.55,
        min_bm25_query_coverage: float = 0.75,
    ) -> None:
        if max_context_characters <= 0:
            raise ValueError("max_context_characters must be positive")
        if minimum_retrieval_results <= 0:
            raise ValueError("minimum_retrieval_results must be positive")
        if not 0.0 <= min_semantic_relevance <= 1.0:
            raise ValueError("min_semantic_relevance must be between 0 and 1")
        if not 0.0 <= min_bm25_query_coverage <= 1.0:
            raise ValueError("min_bm25_query_coverage must be between 0 and 1")

        self.retriever = retriever
        self.chat_model = chat_model
        self.max_context_characters = max_context_characters
        self.minimum_retrieval_results = minimum_retrieval_results
        self.min_semantic_relevance = min_semantic_relevance
        self.min_bm25_query_coverage = min_bm25_query_coverage

    def answer(self, question: str) -> AnswerResult:
        """Answer a question from retrieved book passages."""
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")

        results = self.retriever.retrieve(question)
        retrieved_chunks = [
            {
                "chunk_id": str(result.document.metadata["chunk_id"]),
                "page_number": int(result.document.metadata["page_number"]),
                "semantic_distance": result.semantic_distance,
                "semantic_relevance": result.semantic_relevance,
                "bm25_score": result.bm25_score,
                "bm25_query_coverage": result.bm25_query_coverage,
                "rrf_score": result.rrf_score,
                "matched_by": result.matched_by,
            }
            for result in results
        ]

        relevant = [
            result
            for result in results
            if (
                result.bm25_query_coverage is not None
                and result.bm25_query_coverage >= self.min_bm25_query_coverage
            )
            or (
                result.semantic_relevance is not None
                and result.semantic_relevance >= self.min_semantic_relevance
            )
        ]
        if len(relevant) < self.minimum_retrieval_results:
            return AnswerResult(
                answer=(
                    "The retrieved context does not contain enough relevant information "
                    "to answer this question from the book."
                ),
                sources=[],
                retrieved_chunks=retrieved_chunks,
            )

        context, sources = build_context(
            relevant,
            max_characters=self.max_context_characters,
        )
        prompt = GROUNDING_PROMPT.invoke(
            {
                "question": question,
                "context": context,
            }
        )
        response = self.chat_model.invoke(prompt)
        content = response.content
        if isinstance(content, list):
            content = "".join(
                (
                    str(item.get("text", ""))
                    if item.get("type") not in {"reasoning", "thinking"}
                    else ""
                )
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        answer = str(content).strip()
        if not answer:
            raise RuntimeError("The chat model returned an empty final answer.")

        return AnswerResult(
            answer=answer,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
        )
