"""Validated request and response schemas exposed by the BookQA API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bookqa.api.config import MAX_QUESTION_LENGTH

HealthState = Literal["ready", "unavailable", "not_checked"]


class QuestionRequest(BaseModel):
    """Question submitted for grounded answer generation."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def strip_and_require_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question cannot be blank.")
        return question


class CitationResponse(BaseModel):
    """A page-level citation containing one or more supporting chunk IDs."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    chunk_ids: list[str] = Field(min_length=1)


class RetrievedSourceResponse(BaseModel):
    """Retrieval metadata without document text or extracted passages."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    page_number: int = Field(ge=1)
    semantic_distance: float | None
    semantic_relevance: float | None
    bm25_score: float | None
    bm25_query_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    rrf_score: float = Field(ge=0.0)
    matched_by: list[Literal["semantic", "bm25"]]


class AskResponse(BaseModel):
    """Generated answer, page references, and non-text retrieval metadata."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[CitationResponse]
    retrieved_sources: list[RetrievedSourceResponse]
    refused: bool
    processing_time_ms: float = Field(ge=0.0)


class HealthComponents(BaseModel):
    """Public readiness states without backend addresses or exception details."""

    model_config = ConfigDict(extra="forbid")

    authentication: HealthState
    ollama_server: HealthState
    configured_model: HealthState
    embedding_model: HealthState
    vector_database: HealthState
    rag_pipeline: HealthState


class HealthResponse(BaseModel):
    """Readiness response intended for health probes."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    components: HealthComponents
