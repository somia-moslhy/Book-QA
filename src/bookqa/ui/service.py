import json
import re
import sqlite3
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

import chromadb
import pymupdf
import torch
import yaml

from bookqa.indexing.embedder import create_embedding_model
from bookqa.indexing.vector_store import create_vector_store
from bookqa.rag.llm import create_chat_model
from bookqa.rag.pipeline import AnswerResult, BookQAPipeline
from bookqa.retrieval.hybrid import HybridRetriever

_PAGE_REFERENCE = re.compile(
    r"\b(?:pages?|pp?\.?)\s+(\d+(?:\s*(?:,|and)\s*\d+|\s*[-\u2013]\s*\d+)*)",
    re.IGNORECASE,
)
_PAGE_RANGE = re.compile(r"^(\d+)\s*[-\u2013]\s*(\d+)$")


@dataclass(frozen=True)
class CitationAudit:
    """Page-number references found in an answer and whether context included them."""

    cited_pages: tuple[int, ...]
    matched_pages: tuple[int, ...]
    unmatched_pages: tuple[int, ...]


@dataclass(frozen=True)
class AnswerDisplay:
    """UI-ready answer data with retrieved and context source pages kept distinct."""

    answer: str
    retrieved_pages: tuple[int, ...]
    context_pages: tuple[int, ...]
    retrieved_chunks: tuple[dict[str, object], ...]
    citation_audit: CitationAudit
    is_refusal: bool


@dataclass(frozen=True)
class HealthIndicator:
    """Runtime state for one local service or application component."""

    state: Literal["ready", "unavailable", "not_checked"]
    details: str


@dataclass(frozen=True)
class SystemHealth:
    """Independent health states for the resources needed by BookQA."""

    ollama_server: HealthIndicator
    language_model: HealthIndicator
    embedding_model: HealthIndicator
    vector_database: HealthIndicator
    rag_pipeline: HealthIndicator
    source_pdf: HealthIndicator


@dataclass(frozen=True)
class AppResources:
    """Cached backend resources, statistics, and runtime health states."""

    pipeline: BookQAPipeline | None
    pdf_path: Path
    pdf_page_count: int | None
    chunk_count: int
    indexed_page_count: int
    vector_document_count: int
    model_name: str
    health: SystemHealth


class AppSetupError(RuntimeError):
    """Raised when required local BookQA configuration or index data is unavailable."""


def audit_page_citations(answer: str, context_pages: set[int]) -> CitationAudit:
    """Match cited page numbers to pages supplied as context, not factual claims."""
    cited_pages: set[int] = set()
    for match in _PAGE_REFERENCE.finditer(answer):
        references = re.split(r"\s*(?:,|and)\s*", match.group(1))
        for reference in references:
            page_range = _PAGE_RANGE.fullmatch(reference.strip())
            if page_range:
                first, last = (int(value) for value in page_range.groups())
                if first <= last and last - first <= 100:
                    cited_pages.update(range(first, last + 1))
                else:
                    cited_pages.update((first, last))
            else:
                cited_pages.add(int(reference))

    ordered_cited = tuple(sorted(cited_pages))
    return CitationAudit(
        cited_pages=ordered_cited,
        matched_pages=tuple(page for page in ordered_cited if page in context_pages),
        unmatched_pages=tuple(page for page in ordered_cited if page not in context_pages),
    )


def prepare_answer(result: AnswerResult) -> AnswerDisplay:
    """Build distinct retrieved-page, context-page, and citation-audit data."""
    retrieved_pages = tuple(
        sorted({int(chunk["page_number"]) for chunk in result.retrieved_chunks})
    )
    context_pages = tuple(sorted({int(source["page_number"]) for source in result.sources}))
    is_refusal = (
        not result.sources
        and "does not contain enough relevant information" in result.answer.casefold()
    )
    return AnswerDisplay(
        answer=_without_sources_section(result.answer),
        retrieved_pages=retrieved_pages,
        context_pages=context_pages,
        retrieved_chunks=tuple(result.retrieved_chunks),
        citation_audit=audit_page_citations(result.answer, set(context_pages)),
        is_refusal=is_refusal,
    )


def _without_sources_section(answer: str) -> str:
    """Move a trailing generated Sources section to the compact UI source list."""
    match = re.search(
        r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?sources(?:\*\*)?[ \t]*:?.*$",
        answer,
    )
    if match is None:
        return answer.strip()
    return answer[: match.start()].rstrip()


def answer_question(pipeline: BookQAPipeline, question: str) -> AnswerDisplay:
    """Run the existing RAG pipeline and prepare its result for the UI."""
    return prepare_answer(pipeline.answer(question))


def clear_conversation_state(session_state: MutableMapping[str, object]) -> None:
    """Clear chat messages and per-message page choices without touching app resources."""
    session_state["messages"] = []
    for key in tuple(session_state):
        if key.startswith("source_page_"):
            del session_state[key]


def _read_yaml(path: Path) -> dict[str, object]:
    try:
        with path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError as exc:
        raise AppSetupError(f"Required configuration file is missing: {path}") from exc
    except OSError as exc:
        raise AppSetupError(f"Could not read configuration file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise AppSetupError(f"Could not parse configuration file {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise AppSetupError(f"Configuration file must contain a YAML mapping: {path}")
    return config


def _not_checked(details: str) -> HealthIndicator:
    return HealthIndicator(state="not_checked", details=details)


def _unavailable(details: str) -> HealthIndicator:
    return HealthIndicator(state="unavailable", details=details)


def _check_ollama(
    base_url: str,
    model_name: str,
) -> tuple[HealthIndicator, HealthIndicator]:
    """Check the local Ollama endpoint and configured model independently."""
    endpoint = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(endpoint, timeout=3) as response:
            model_list = json.load(response)
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return (
            _unavailable(f"Cannot reach Ollama at {base_url}. Start Ollama and retry. {exc}"),
            _not_checked("Model availability was not checked because Ollama is unreachable."),
        )

    if not isinstance(model_list, dict) or not isinstance(model_list.get("models"), list):
        return (
            _unavailable("Ollama returned an invalid model-list response."),
            _not_checked("Model availability could not be determined from the Ollama response."),
        )

    server_health = HealthIndicator(
        state="ready",
        details=f"Connected to Ollama at {base_url}.",
    )
    available_models = {
        str(model.get("name", ""))
        for model in model_list.get("models", [])
        if isinstance(model, dict)
    }
    if model_name in available_models:
        model_health = HealthIndicator(
            state="ready",
            details=f"Configured model '{model_name}' is available locally.",
        )
    else:
        model_health = _unavailable(
            f"Model '{model_name}' is not installed. Install it locally with "
            f"`ollama pull {model_name}`."
        )
    return server_health, model_health


def load_app_resources(project_root: Path) -> AppResources:
    """Load existing project resources without building or modifying the index."""
    config_values: dict[str, dict[str, object] | None] = {}
    config_errors: dict[str, str] = {}
    for name in ("embedding", "index", "rag"):
        try:
            config_values[name] = _read_yaml(project_root / "configs" / f"{name}.yaml")
        except AppSetupError as exc:
            config_values[name] = None
            config_errors[name] = str(exc)

    embedding_config = config_values["embedding"]
    index_config = config_values["index"]
    rag_config = config_values["rag"]

    chunks: list[dict[str, str | int]] | None = None
    chunk_count = 0
    indexed_page_count = 0
    if index_config is None:
        chunks_health = _not_checked(config_errors["index"])
    else:
        chunks_path = project_root / str(index_config.get("chunks_path", ""))
        try:
            loaded_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            chunks_health = _unavailable(f"Chunk metadata is unavailable at {chunks_path}.")
        except OSError as exc:
            chunks_health = _unavailable(f"Could not read chunk metadata at {chunks_path}: {exc}")
        except json.JSONDecodeError as exc:
            chunks_health = _unavailable(f"Chunk metadata is not valid JSON: {exc}")
        else:
            if (
                isinstance(loaded_chunks, list)
                and loaded_chunks
                and all(
                    isinstance(chunk, dict)
                    and all(
                        key in chunk for key in ("text", "chunk_id", "parent_id", "page_number")
                    )
                    for chunk in loaded_chunks
                )
            ):
                try:
                    indexed_page_count = len({int(chunk["page_number"]) for chunk in loaded_chunks})
                except (TypeError, ValueError):
                    chunks_health = _unavailable(
                        f"Chunk metadata at {chunks_path} contains invalid page numbers."
                    )
                else:
                    chunks = loaded_chunks
                    chunk_count = len(chunks)
                    chunks_health = HealthIndicator(
                        state="ready",
                        details=(
                            f"Loaded {chunk_count:,} chunks across {indexed_page_count:,} pages."
                        ),
                    )
            else:
                chunks_health = _unavailable(
                    f"Chunk metadata at {chunks_path} is empty or has an invalid structure."
                )

    vector_document_count = 0
    persist_directory: Path | None = None
    if index_config is None:
        vector_health = _not_checked(config_errors["index"])
    else:
        persist_directory = project_root / str(index_config.get("persist_directory", ""))
        database_path = persist_directory / "chroma.sqlite3"
        if not database_path.is_file():
            vector_health = _unavailable(f"Chroma vector index is unavailable at {database_path}.")
        else:
            try:
                collection = chromadb.PersistentClient(path=str(persist_directory)).get_collection(
                    str(index_config.get("collection_name", ""))
                )
                vector_document_count = collection.count()
            except chromadb.errors.NotFoundError:
                vector_health = _unavailable(
                    f"Chroma collection '{index_config.get('collection_name', '')}' was not found."
                )
            except (OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
                vector_health = _unavailable(f"Could not open the Chroma vector index: {exc}")
            else:
                if vector_document_count:
                    vector_health = HealthIndicator(
                        state="ready",
                        details=(
                            f"Persistent Chroma collection has {vector_document_count:,} documents."
                        ),
                    )
                else:
                    vector_health = _unavailable("The Chroma collection is empty.")

    pdf_path = project_root / "data" / "raw" / "ai_engineering.pdf"
    pdf_page_count: int | None = None
    if pdf_path.is_file():
        try:
            with pymupdf.open(pdf_path) as pdf:
                pdf_page_count = len(pdf)
        except (OSError, pymupdf.FileDataError) as exc:
            pdf_health = _unavailable(f"The book PDF could not be opened: {exc}")
    else:
        pdf_health = _unavailable(f"The book PDF is unavailable at {pdf_path}.")
    if pdf_page_count is not None and pdf_page_count > 0:
        pdf_health = HealthIndicator(
            state="ready",
            details=f"Source PDF is available with {pdf_page_count:,} physical pages.",
        )
    elif pdf_page_count == 0:
        pdf_health = _unavailable("The source PDF contains no pages.")

    provider = str(rag_config.get("provider", "ollama")).lower() if rag_config else None
    model_name = str(rag_config.get("model", "")) if rag_config else "Not configured"
    if rag_config is None:
        ollama_health = _not_checked(config_errors["rag"])
        model_health = _not_checked("Model availability was not checked without RAG configuration.")
    elif provider != "ollama":
        ollama_health = _not_checked(
            "Ollama was not checked because the configured provider is not Ollama."
        )
        model_health = _unavailable(
            f"Streamlit supports local Ollama only; configured provider is '{provider}'."
        )
    else:
        base_url = str(rag_config.get("base_url") or "http://localhost:11434")
        ollama_health, model_health = _check_ollama(base_url, model_name)

    embedding_model = None
    if embedding_config is None:
        embedding_health = _not_checked(config_errors["embedding"])
    else:
        embedding_options = dict(embedding_config)
        configured_device = str(embedding_config.get("device", "cpu"))
        embedding_note: str | None = None
        if configured_device.startswith("cuda") and not torch.cuda.is_available():
            embedding_options["device"] = "cpu"
            embedding_note = (
                f"Embeddings are configured for {configured_device}, but CUDA is unavailable. "
                "Using CPU for this session."
            )
        try:
            embedding_options["local_files_only"] = True
            embedding_model = create_embedding_model(**embedding_options)
        except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
            embedding_health = _unavailable(
                f"Embedding model could not be initialized locally: {exc}"
            )
        else:
            embedding_health = HealthIndicator(
                state="ready",
                details=embedding_note
                or f"Embedding model '{embedding_config.get('model_name', '')}' initialized.",
            )

    dependencies = (
        ("Ollama server", ollama_health),
        ("configured language model", model_health),
        ("embedding model", embedding_health),
        ("Chroma vector database", vector_health),
    )
    not_ready = [
        f"{name}: {health.details}" for name, health in dependencies if health.state != "ready"
    ]
    pipeline: BookQAPipeline | None = None
    if chunks is None:
        not_ready.append(f"chunk metadata: {chunks_health.details}")

    if not_ready:
        pipeline_health = _unavailable("RAG pipeline was not initialized. " + " ".join(not_ready))
    elif (
        embedding_model is None
        or persist_directory is None
        or index_config is None
        or chunks is None
        or rag_config is None
        or provider is None
    ):
        pipeline_health = _unavailable("RAG pipeline dependencies were not initialized.")
    else:
        try:
            vector_store = create_vector_store(
                embedding_model=embedding_model,
                persist_directory=persist_directory,
                collection_name=str(index_config["collection_name"]),
            )
            retriever = HybridRetriever(
                vector_store=vector_store,
                chunks=chunks,
                semantic_k=int(rag_config["semantic_k"]),
                bm25_k=int(rag_config["bm25_k"]),
            )
            chat_model = create_chat_model(
                provider=str(provider),
                model=model_name,
                temperature=float(rag_config["temperature"]),
                base_url=rag_config.get("base_url"),
            )
            pipeline = BookQAPipeline(
                retriever=retriever,
                chat_model=chat_model,
                max_context_characters=int(rag_config["max_context_characters"]),
                minimum_retrieval_results=int(rag_config["minimum_retrieval_results"]),
                min_semantic_relevance=float(rag_config["min_semantic_relevance"]),
                min_bm25_query_coverage=float(rag_config["min_bm25_query_coverage"]),
            )
        except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
            pipeline_health = _unavailable(f"RAG pipeline could not be initialized: {exc}")
        else:
            pipeline_health = HealthIndicator(
                state="ready",
                details="Retriever and local chat model are initialized.",
            )

    return AppResources(
        pipeline=pipeline,
        pdf_path=pdf_path,
        pdf_page_count=pdf_page_count,
        chunk_count=chunk_count,
        indexed_page_count=indexed_page_count,
        vector_document_count=vector_document_count,
        model_name=model_name,
        health=SystemHealth(
            ollama_server=ollama_health,
            language_model=model_health,
            embedding_model=embedding_health,
            vector_database=vector_health,
            rag_pipeline=pipeline_health,
            source_pdf=pdf_health,
        ),
    )
