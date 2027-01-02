"""HTTP routes for health probes and authenticated question answering."""

import asyncio
import logging
import traceback
from http import HTTPStatus
from pathlib import Path
from time import perf_counter
from typing import Annotated

import httpx
import ollama
from fastapi import APIRouter, Depends, HTTPException, Request, status
from langchain_core.exceptions import LangChainException

from bookqa.api.auth import require_api_key
from bookqa.api.resources import BackendRuntime
from bookqa.api.schemas import (
    AskResponse,
    CitationResponse,
    HealthComponents,
    HealthResponse,
    QuestionRequest,
    RetrievedSourceResponse,
)
from bookqa.rag.pipeline import AnswerResult

logger = logging.getLogger(__name__)
router = APIRouter()


def _runtime(request: Request) -> BackendRuntime:
    return request.app.state.runtime


async def _run_pipeline(
    request: Request,
    question: str,
) -> AnswerResult:
    runtime = _runtime(request)
    if runtime.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The BookQA answer service is not ready.",
        )
    pipeline = runtime.pipeline
    semaphore: asyncio.Semaphore = request.app.state.inference_semaphore
    settings = request.app.state.settings

    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=settings.queue_timeout_seconds)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="The local inference service is at capacity. Retry shortly.",
            headers={"Retry-After": "1"},
        ) from exc

    keep_capacity_until_worker_finishes = False
    try:
        loop = asyncio.get_running_loop()
        inference: asyncio.Future[AnswerResult] = loop.run_in_executor(
            None,
            pipeline.answer,
            question,
        )
        try:
            return await asyncio.wait_for(
                asyncio.shield(inference),
                timeout=settings.inference_timeout_seconds,
            )
        except TimeoutError as exc:
            keep_capacity_until_worker_finishes = True
            inference.add_done_callback(lambda future: _release_after_worker(future, semaphore))
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Local answer generation exceeded its configured time limit.",
            ) from exc
        except asyncio.CancelledError:
            keep_capacity_until_worker_finishes = True
            inference.add_done_callback(lambda future: _release_after_worker(future, semaphore))
            raise
    finally:
        if not keep_capacity_until_worker_finishes:
            semaphore.release()


def _release_after_worker(
    future: asyncio.Future[AnswerResult],
    semaphore: asyncio.Semaphore,
) -> None:
    """Consume background-worker errors and retain capacity until work is complete."""
    try:
        future.exception()
    except asyncio.CancelledError:
        pass
    semaphore.release()


def _log_inference_failure(exception: Exception) -> None:
    """Log exception type and stack locations without request or exception contents."""
    frames = traceback.extract_tb(exception.__traceback__)
    stack_locations = " <- ".join(
        f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}" for frame in frames
    )
    logger.error(
        "BookQA inference failed (%s.%s); stack: %s",
        type(exception).__module__,
        type(exception).__qualname__,
        stack_locations,
    )


@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health(request: Request) -> HealthResponse:
    """Return readiness states only; do not disclose addresses or failure details."""
    runtime = _runtime(request)
    runtime_health = runtime.health
    components = HealthComponents(
        authentication=runtime_health.authentication,
        ollama_server=runtime_health.ollama_server,
        configured_model=runtime_health.configured_model,
        embedding_model=runtime_health.embedding_model,
        vector_database=runtime_health.vector_database,
        rag_pipeline=runtime_health.rag_pipeline,
    )
    return HealthResponse(
        status="ready" if runtime_health.is_ready and runtime.pipeline is not None else "not_ready",
        components=components,
    )


@router.post(
    "/api/v1/ask",
    response_model=AskResponse,
    tags=["question answering"],
    dependencies=[Depends(require_api_key)],
)
async def ask(
    body: QuestionRequest,
    request: Request,
    runtime: Annotated[BackendRuntime, Depends(_runtime)],
) -> AskResponse:
    """Return a grounded answer and source metadata without exposing chunk text."""
    settings = request.app.state.settings
    if len(body.question) > settings.max_question_chars:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Question cannot exceed {settings.max_question_chars} characters.",
        )

    limiter = request.app.state.rate_limiter
    client_id = request.client.host if request.client is not None else "unknown"
    retry_after = limiter.check(client_id)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Request rate limit exceeded.",
            headers={"Retry-After": str(retry_after)},
        )

    if runtime.pipeline is None or not runtime.health.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The BookQA answer service is not ready.",
        )

    started_at = perf_counter()
    try:
        result = await _run_pipeline(request, body.question)
    except HTTPException:
        raise
    except (
        httpx.HTTPError,
        ollama.RequestError,
        ollama.ResponseError,
        LangChainException,
        ConnectionError,
        TimeoutError,
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        _log_inference_failure(exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The local answer service failed to process the question.",
        ) from None

    citation_chunks: dict[int, set[str]] = {}
    for source in result.sources:
        page_number = int(source["page_number"])
        citation_chunks.setdefault(page_number, set()).add(str(source["chunk_id"]))

    citations = [
        CitationResponse(page_number=page, chunk_ids=sorted(chunk_ids))
        for page, chunk_ids in sorted(citation_chunks.items())
    ]
    retrieved_sources = [
        RetrievedSourceResponse(
            chunk_id=str(source["chunk_id"]),
            page_number=int(source["page_number"]),
            semantic_distance=source["semantic_distance"],
            semantic_relevance=source["semantic_relevance"],
            bm25_score=source["bm25_score"],
            bm25_query_coverage=source["bm25_query_coverage"],
            rrf_score=float(source["rrf_score"]),
            matched_by=list(source["matched_by"]),
        )
        for source in result.retrieved_chunks
    ]
    return AskResponse(
        answer=result.answer,
        citations=citations,
        retrieved_sources=retrieved_sources,
        refused=not bool(result.sources),
        processing_time_ms=round((perf_counter() - started_at) * 1000.0, 2),
    )
