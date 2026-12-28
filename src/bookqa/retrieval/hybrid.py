import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document

from bookqa.retrieval.search import search_chunks

_BM25_STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}


@dataclass(frozen=True)
class RetrievalResult:
    """A hybrid result with independently represented retrieval scores."""

    document: Document
    semantic_distance: float | None
    semantic_relevance: float | None
    bm25_score: float | None
    bm25_query_coverage: float | None
    rrf_score: float
    matched_by: tuple[Literal["semantic", "bm25"], ...]


class HybridRetriever:
    """Combine Chroma semantic search with local BM25 lexical search."""

    def __init__(
        self,
        vector_store: Chroma,
        chunks: list[dict[str, str | int]],
        semantic_k: int = 8,
        bm25_k: int = 8,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.semantic_k = semantic_k
        self.bm25_k = bm25_k
        self.rrf_k = rrf_k
        self.documents = [
            Document(
                page_content=str(chunk["text"]),
                metadata={
                    "chunk_id": str(chunk["chunk_id"]),
                    "parent_id": str(chunk["parent_id"]),
                    "page_number": int(chunk["page_number"]),
                },
            )
            for chunk in chunks
        ]
        self._term_frequencies = [
            Counter(self._tokenize(doc.page_content)) for doc in self.documents
        ]
        self._document_lengths = [sum(tokens.values()) for tokens in self._term_frequencies]
        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for frequencies in self._term_frequencies:
            document_frequency.update(frequencies.keys())
        self._idf = {
            term: math.log(1.0 + (len(self.documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if token not in _BM25_STOP_WORDS
        ]

    def _bm25_scores(self, query: str) -> list[tuple[int, float, float]]:
        query_terms = set(self._tokenize(query))
        if not query_terms:
            return []

        scored: list[tuple[int, float, float]] = []

        for index, frequencies in enumerate(self._term_frequencies):
            score = 0.0
            matched_terms = 0
            length = self._document_lengths[index]
            length_normalization = (
                1.0
                - 0.75
                + 0.75
                * length
                / max(
                    self._average_document_length,
                    1.0,
                )
            )

            for term in set(query_terms):
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                matched_terms += 1
                score += self._idf.get(term, 0.0) * (
                    frequency * 2.2 / (frequency + 1.2 * length_normalization)
                )

            if score > 0:
                scored.append((index, score, matched_terms / len(query_terms)))

        return sorted(scored, key=lambda item: item[1], reverse=True)[: self.bm25_k]

    def retrieve(self, query: str) -> list[RetrievalResult]:
        """Return reciprocal-rank-fused semantic and BM25 candidates."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        semantic_results = search_chunks(
            self.vector_store,
            query,
            k=self.semantic_k,
        )
        fusion: dict[str, float] = {}
        documents: dict[str, Document] = {}
        semantic_distances: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        bm25_query_coverages: dict[str, float] = {}
        matched_by: dict[str, set[Literal["semantic", "bm25"]]] = {}

        for rank, (document, distance) in enumerate(semantic_results, start=1):
            chunk_id = str(document.metadata["chunk_id"])
            documents[chunk_id] = document
            semantic_distances[chunk_id] = distance
            matched_by.setdefault(chunk_id, set()).add("semantic")
            fusion[chunk_id] = fusion.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, (index, score, query_coverage) in enumerate(
            self._bm25_scores(query),
            start=1,
        ):
            document = self.documents[index]
            chunk_id = str(document.metadata["chunk_id"])
            documents[chunk_id] = document
            bm25_scores[chunk_id] = score
            bm25_query_coverages[chunk_id] = query_coverage
            matched_by.setdefault(chunk_id, set()).add("bm25")
            fusion[chunk_id] = fusion.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(fusion.items(), key=lambda item: item[1], reverse=True)
        return [
            RetrievalResult(
                document=documents[chunk_id],
                semantic_distance=semantic_distances.get(chunk_id),
                semantic_relevance=(
                    1.0 - semantic_distances[chunk_id] if chunk_id in semantic_distances else None
                ),
                bm25_score=bm25_scores.get(chunk_id),
                bm25_query_coverage=bm25_query_coverages.get(chunk_id),
                rrf_score=fusion_score,
                matched_by=tuple(
                    source for source in ("semantic", "bm25") if source in matched_by[chunk_id]
                ),
            )
            for chunk_id, fusion_score in ranked
        ]
