import json
from unittest.mock import Mock
from urllib.error import URLError

from bookqa.rag.pipeline import AnswerResult
from bookqa.ui.service import (
    _check_ollama,
    audit_page_citations,
    clear_conversation_state,
    prepare_answer,
)


def test_audit_page_citations_matches_only_context_pages() -> None:
    audit = audit_page_citations(
        "The book explains RAG on pages 341-342 and discusses trade-offs on page 350.",
        context_pages={341, 342},
    )

    assert audit.cited_pages == (341, 342, 350)
    assert audit.matched_pages == (341, 342)
    assert audit.unmatched_pages == (350,)


def test_audit_page_citations_handles_common_page_notation() -> None:
    audit = audit_page_citations(
        "See p. 341, pp. 342 and 344.",
        context_pages={341, 342, 344},
    )

    assert audit.cited_pages == (341, 342, 344)
    assert audit.matched_pages == audit.cited_pages
    assert audit.unmatched_pages == ()


def test_audit_page_citations_reports_no_citations() -> None:
    audit = audit_page_citations(
        "The retrieved book content does not answer this question.",
        context_pages={10},
    )

    assert audit.cited_pages == ()
    assert audit.matched_pages == ()
    assert audit.unmatched_pages == ()


def test_prepare_answer_distinguishes_retrieved_and_context_pages() -> None:
    result = AnswerResult(
        answer="The book describes this on page 12.",
        sources=[{"page_number": 12, "chunk_id": "page_0012_chunk_001"}],
        retrieved_chunks=[
            {
                "page_number": 12,
                "chunk_id": "page_0012_chunk_001",
                "semantic_relevance": 0.8,
                "bm25_score": None,
                "rrf_score": 0.02,
                "matched_by": ("semantic",),
            },
            {
                "page_number": 13,
                "chunk_id": "page_0013_chunk_001",
                "semantic_relevance": 0.4,
                "bm25_score": 1.2,
                "rrf_score": 0.01,
                "matched_by": ("bm25",),
            },
        ],
    )

    display = prepare_answer(result)

    assert display.retrieved_pages == (12, 13)
    assert display.context_pages == (12,)
    assert display.citation_audit.matched_pages == (12,)
    assert display.citation_audit.unmatched_pages == ()


def test_prepare_answer_moves_sources_to_unique_page_references() -> None:
    result = AnswerResult(
        answer=(
            "RAG retrieves relevant passages (page 12).\n\nSources:\n- pages 12 and 14\n- page 12"
        ),
        sources=[
            {"page_number": 12, "chunk_id": "chunk-12"},
            {"page_number": 14, "chunk_id": "chunk-14"},
        ],
        retrieved_chunks=[],
    )

    display = prepare_answer(result)

    assert display.answer == "RAG retrieves relevant passages (page 12)."
    assert display.citation_audit.cited_pages == (12, 14)
    assert display.citation_audit.matched_pages == (12, 14)
    assert not display.is_refusal


def test_prepare_answer_marks_insufficient_context_refusal() -> None:
    display = prepare_answer(
        AnswerResult(
            answer=(
                "The retrieved context does not contain enough relevant information "
                "to answer this question from the book."
            ),
            sources=[],
            retrieved_chunks=[],
        )
    )

    assert display.is_refusal
    assert display.citation_audit.cited_pages == ()


def test_clear_conversation_state_removes_only_chat_and_page_selections() -> None:
    state: dict[str, object] = {
        "messages": [{"role": "user", "content": "Question"}],
        "source_page_2": 341,
        "source_page_8": 350,
        "unrelated_setting": "preserve",
    }

    clear_conversation_state(state)

    assert state == {"messages": [], "unrelated_setting": "preserve"}


def test_check_ollama_reports_server_and_model_states(monkeypatch) -> None:
    response = Mock()
    response.read.return_value = json.dumps({"models": [{"name": "qwen3.5:2b"}]})
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=None)
    monkeypatch.setattr("bookqa.ui.service.urlopen", lambda *args, **kwargs: response)

    server, model = _check_ollama("http://localhost:11434", "qwen3.5:2b")

    assert server.state == "ready"
    assert model.state == "ready"


def test_check_ollama_reports_missing_configured_model(monkeypatch) -> None:
    response = Mock()
    response.read.return_value = json.dumps({"models": [{"name": "llama3.1:8b"}]})
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=None)
    monkeypatch.setattr("bookqa.ui.service.urlopen", lambda *args, **kwargs: response)

    server, model = _check_ollama("http://localhost:11434", "qwen3.5:2b")

    assert server.state == "ready"
    assert model.state == "unavailable"
    assert "ollama pull qwen3.5:2b" in model.details


def test_check_ollama_distinguishes_unreachable_server_from_untested_model(monkeypatch) -> None:
    def fail_to_connect(*args, **kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr("bookqa.ui.service.urlopen", fail_to_connect)

    server, model = _check_ollama("http://localhost:11434", "qwen3.5:2b")

    assert server.state == "unavailable"
    assert model.state == "not_checked"
