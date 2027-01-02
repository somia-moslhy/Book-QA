import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from bookqa.api.application import create_app
from bookqa.api.config import APISettings
from bookqa.api.resources import BackendRuntime, RuntimeHealth, initialize_backend
from bookqa.api.schemas import AskResponse, QuestionRequest
from bookqa.rag.pipeline import AnswerResult

TEST_API_KEY = "test-api-key-" + ("x" * 32)
QUESTION = "What is the difference between RAG and fine-tuning?"


class FakePipeline:
    def __init__(
        self,
        result: AnswerResult | None = None,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.result = result or AnswerResult(
            answer="RAG retrieves external knowledge. Sources: page 341.",
            sources=[
                {"page_number": 341, "chunk_id": "page_0341_chunk_001"},
                {"page_number": 341, "chunk_id": "page_0341_chunk_002"},
            ],
            retrieved_chunks=[
                {
                    "chunk_id": "page_0341_chunk_001",
                    "page_number": 341,
                    "semantic_distance": 0.2,
                    "semantic_relevance": 0.8,
                    "bm25_score": None,
                    "bm25_query_coverage": None,
                    "rrf_score": 0.03,
                    "matched_by": ("semantic",),
                }
            ],
        )
        self.error = error
        self.delay_seconds = delay_seconds

    def answer(self, question: str) -> AnswerResult:
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.result


def _health(
    *,
    authentication: str = "ready",
    ollama_server: str = "ready",
    configured_model: str = "ready",
    embedding_model: str = "ready",
    vector_database: str = "ready",
    rag_pipeline: str = "ready",
) -> RuntimeHealth:
    return RuntimeHealth(
        authentication=authentication,
        ollama_server=ollama_server,
        configured_model=configured_model,
        embedding_model=embedding_model,
        vector_database=vector_database,
        rag_pipeline=rag_pipeline,
    )


def _client(
    pipeline: FakePipeline | None = None,
    *,
    health: RuntimeHealth | None = None,
    api_key: str | None = TEST_API_KEY,
    max_question_chars: int = 2_000,
    max_request_body_bytes: int = 32_768,
    max_requests_per_minute: int = 30,
    inference_timeout_seconds: float = 1.0,
) -> TestClient:
    settings = APISettings(
        project_root=Path.cwd(),
        api_key=api_key,
        max_question_chars=max_question_chars,
        max_request_body_bytes=max_request_body_bytes,
        max_requests_per_minute=max_requests_per_minute,
        inference_timeout_seconds=inference_timeout_seconds,
        queue_timeout_seconds=0.2,
    )
    runtime = BackendRuntime(
        pipeline=pipeline or FakePipeline(),
        health=health or _health(),
    )
    return TestClient(create_app(settings, runtime_loader=lambda _: runtime))


def test_health_reports_ready_components_without_internal_details() -> None:
    with _client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "components": {
            "authentication": "ready",
            "ollama_server": "ready",
            "configured_model": "ready",
            "embedding_model": "ready",
            "vector_database": "ready",
            "rag_pipeline": "ready",
        },
    }


def test_application_initializes_resources_once_during_lifespan() -> None:
    runtime = BackendRuntime(pipeline=FakePipeline(), health=_health())
    runtime_loader = Mock(return_value=runtime)
    settings = APISettings(project_root=Path.cwd(), api_key=TEST_API_KEY)

    with TestClient(create_app(settings, runtime_loader=runtime_loader)) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert client.get("/health").json()["status"] == "ready"

    runtime_loader.assert_called_once_with(settings)


def test_swagger_documents_the_api_key_header() -> None:
    with _client() as client:
        docs = client.get("/docs")
        openapi = client.get("/openapi.json").json()

    assert docs.status_code == 200
    assert any(
        definition.get("name") == "X-API-Key"
        for definition in openapi["components"]["securitySchemes"].values()
    )


def test_health_reports_unavailable_resources_as_not_ready() -> None:
    runtime_health = _health(ollama_server="unavailable", rag_pipeline="unavailable")
    with _client(health=runtime_health) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "not_ready"
    assert response.json()["components"]["ollama_server"] == "unavailable"
    assert "localhost" not in response.text


def test_successful_answer_returns_deduplicated_citations_and_no_passages() -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": QUESTION},
        )

    assert response.status_code == 200
    result = AskResponse.model_validate(response.json())
    assert result.answer.startswith("RAG retrieves")
    assert result.citations[0].page_number == 341
    assert result.citations[0].chunk_ids == [
        "page_0341_chunk_001",
        "page_0341_chunk_002",
    ]
    assert len(result.retrieved_sources) == 1
    assert result.retrieved_sources[0].semantic_relevance == 0.8
    assert result.refused is False
    assert result.processing_time_ms >= 0
    assert "page_content" not in response.text


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_invalid_questions_are_rejected(question: str) -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": question},
        )

    assert response.status_code == 422


def test_configured_question_length_limit_is_applied() -> None:
    with _client(max_question_chars=10) as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": "This question is too long"},
        )

    assert response.status_code == 422
    assert "10 characters" in response.json()["detail"]


def test_configured_request_body_limit_is_applied() -> None:
    with _client(max_request_body_bytes=512) as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": "RAG?", "extra": "x" * 1_000},
        )

    assert response.status_code == 413
    assert "size limit" in response.json()["detail"]


def test_invalid_content_length_is_rejected() -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/ask",
            headers={"Content-Length": "invalid"},
            content=b'{"question": "RAG?"}',
        )

    assert response.status_code == 400
    assert "Content-Length" in response.json()["detail"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "incorrect"}])
def test_missing_or_invalid_api_key_is_rejected(headers: dict[str, str]) -> None:
    with _client() as client:
        response = client.post("/api/v1/ask", headers=headers, json={"question": QUESTION})

    assert response.status_code == 401
    assert response.json()["detail"] == "A valid API key is required."


def test_unconfigured_server_api_key_returns_service_unavailable() -> None:
    with _client(api_key=None, health=_health(authentication="unavailable")) as client:
        response = client.post("/api/v1/ask", json={"question": QUESTION})

    assert response.status_code == 503
    assert response.json()["detail"] == "API authentication is not configured."


def test_out_of_scope_question_returns_refusal_and_source_metadata() -> None:
    refusal = AnswerResult(
        answer=(
            "The retrieved context does not contain enough relevant information "
            "to answer this question from the book."
        ),
        sources=[],
        retrieved_chunks=[
            {
                "chunk_id": "page_0100_chunk_001",
                "page_number": 100,
                "semantic_distance": 0.9,
                "semantic_relevance": 0.1,
                "bm25_score": None,
                "bm25_query_coverage": None,
                "rrf_score": 0.01,
                "matched_by": ("semantic",),
            }
        ],
    )
    with _client(FakePipeline(result=refusal)) as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": "A question not answered by the book"},
        )

    assert response.status_code == 200
    assert response.json()["refused"] is True
    assert response.json()["citations"] == []
    assert response.json()["retrieved_sources"][0]["chunk_id"] == "page_0100_chunk_001"


def test_backend_failure_returns_sanitized_error(caplog) -> None:
    private_question = "private question sentinel"
    private_passage = "private passage sentinel"
    private_failure = RuntimeError(f"{private_question} {private_passage} {TEST_API_KEY}")
    with _client(FakePipeline(error=private_failure)) as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": private_question},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == "The local answer service failed to process the question."
    assert private_question not in response.text
    assert private_passage not in response.text
    assert TEST_API_KEY not in response.text
    assert private_question not in caplog.text
    assert private_passage not in caplog.text
    assert TEST_API_KEY not in caplog.text
    assert "RuntimeError" in caplog.text
    assert "stack:" in caplog.text
    assert "routes.py" in caplog.text


def test_unavailable_pipeline_returns_service_unavailable() -> None:
    with _client(
        pipeline=None,
        health=_health(rag_pipeline="unavailable"),
    ) as client:
        client.app.state.runtime = BackendRuntime(
            pipeline=None,
            health=_health(rag_pipeline="unavailable"),
        )
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": QUESTION},
        )

    assert response.status_code == 503


def test_inference_timeout_returns_gateway_timeout() -> None:
    pipeline = FakePipeline(delay_seconds=0.1)
    with _client(pipeline, inference_timeout_seconds=0.01) as client:
        response = client.post(
            "/api/v1/ask",
            headers={"X-API-Key": TEST_API_KEY},
            json={"question": QUESTION},
        )

    assert response.status_code == 504


def test_request_rate_limit_is_applied() -> None:
    with _client(max_requests_per_minute=1) as client:
        headers = {"X-API-Key": TEST_API_KEY}
        first = client.post("/api/v1/ask", headers=headers, json={"question": QUESTION})
        second = client.post("/api/v1/ask", headers=headers, json={"question": QUESTION})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["Retry-After"]


def test_question_and_response_schemas_reject_unexpected_fields() -> None:
    with pytest.raises(ValidationError):
        QuestionRequest.model_validate({"question": QUESTION, "passage": "must not be sent"})

    with pytest.raises(ValidationError):
        AskResponse.model_validate(
            {
                "answer": "Answer",
                "citations": [],
                "retrieved_sources": [],
                "refused": False,
                "processing_time_ms": 1.0,
                "raw_passages": ["not allowed"],
            }
        )


def test_startup_reuses_local_models_and_existing_chroma_index(tmp_path, monkeypatch) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "rag.yaml").write_text(
        """
provider: ollama
model: qwen3.5:2b
temperature: 0.0
semantic_k: 8
bm25_k: 8
max_context_characters: 8000
minimum_retrieval_results: 2
min_semantic_relevance: 0.55
min_bm25_query_coverage: 0.75
""",
        encoding="utf-8",
    )
    (configs / "embedding.yaml").write_text(
        """
model_name: BAAI/bge-small-en-v1.5
device: cpu
batch_size: 16
normalize_embeddings: true
""",
        encoding="utf-8",
    )
    (configs / "index.yaml").write_text(
        """
collection_name: bookqa_test
persist_directory: data/vector_store
chunks_path: data/chunks.json
""",
        encoding="utf-8",
    )
    vector_directory = tmp_path / "data" / "vector_store"
    vector_directory.mkdir(parents=True)
    (vector_directory / "chroma.sqlite3").touch()
    chunks_path = tmp_path / "data" / "chunks.json"
    chunks_path.parent.mkdir(exist_ok=True)
    chunks_path.write_text(
        json.dumps(
            [
                {
                    "text": "Indexed source text.",
                    "chunk_id": "page_0001_chunk_001",
                    "parent_id": "page_0001",
                    "page_number": 1,
                }
            ]
        ),
        encoding="utf-8",
    )

    collection = Mock()
    collection.count.return_value = 1
    chroma_client = Mock()
    chroma_client.get_collection.return_value = collection
    embedding_model = Mock()
    vector_store = Mock()
    mocked_embedding_factory = Mock(return_value=embedding_model)
    mocked_vector_factory = Mock(return_value=vector_store)
    mocked_retriever = Mock()
    mocked_chat_model = Mock()

    monkeypatch.setattr(
        "bookqa.api.resources._check_ollama",
        lambda base_url, model_name: ("ready", "ready"),
    )
    monkeypatch.setattr(
        "bookqa.api.resources.chromadb.PersistentClient",
        lambda path: chroma_client,
    )
    monkeypatch.setattr(
        "bookqa.api.resources.create_embedding_model",
        mocked_embedding_factory,
    )
    monkeypatch.setattr(
        "bookqa.api.resources.create_vector_store",
        mocked_vector_factory,
    )
    monkeypatch.setattr(
        "bookqa.api.resources.HybridRetriever",
        lambda **kwargs: mocked_retriever,
    )
    monkeypatch.setattr(
        "bookqa.api.resources.create_chat_model",
        lambda **kwargs: mocked_chat_model,
    )

    runtime = initialize_backend(
        APISettings(
            project_root=tmp_path,
            api_key=TEST_API_KEY,
            ollama_model="qwen3.5:2b",
        )
    )

    assert runtime.health.is_ready
    assert runtime.pipeline is not None
    assert mocked_embedding_factory.call_args.kwargs["local_files_only"] is True
    mocked_vector_factory.assert_called_once()
    vector_store.add_texts.assert_not_called()
