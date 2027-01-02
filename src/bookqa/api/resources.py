"""Startup initialization and readiness tracking for persistent BookQA resources."""

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

import chromadb
import torch
import yaml

from bookqa.api.config import APISettings
from bookqa.indexing.embedder import create_embedding_model
from bookqa.indexing.vector_store import create_vector_store
from bookqa.rag.llm import create_chat_model
from bookqa.rag.pipeline import BookQAPipeline
from bookqa.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)

HealthState = Literal["ready", "unavailable", "not_checked"]


@dataclass(frozen=True)
class RuntimeHealth:
    """Readiness states for every resource needed to serve authenticated questions."""

    authentication: HealthState
    ollama_server: HealthState
    configured_model: HealthState
    embedding_model: HealthState
    vector_database: HealthState
    rag_pipeline: HealthState

    @property
    def is_ready(self) -> bool:
        """Whether all critical API and RAG components are ready."""
        return all(
            component == "ready"
            for component in (
                self.authentication,
                self.ollama_server,
                self.configured_model,
                self.embedding_model,
                self.vector_database,
                self.rag_pipeline,
            )
        )


@dataclass(frozen=True)
class BackendRuntime:
    """Long-lived pipeline and health state shared by API requests."""

    pipeline: BookQAPipeline | None
    health: RuntimeHealth


def _read_yaml(path: Path) -> dict[str, object]:
    try:
        with path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load configuration file: {path}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")
    return config


def _read_optional_yaml(path: Path) -> dict[str, object] | None:
    try:
        return _read_yaml(path)
    except ValueError as exc:
        logger.warning("BookQA configuration unavailable (%s).", type(exc).__name__)
        return None


def _check_ollama(base_url: str, model_name: str) -> tuple[HealthState, HealthState]:
    endpoint = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(endpoint, timeout=3.0) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError):
        return "unavailable", "not_checked"

    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return "unavailable", "not_checked"

    available_models = {
        str(model.get("name", "")) for model in payload["models"] if isinstance(model, dict)
    }
    return "ready", "ready" if model_name in available_models else "unavailable"


def _load_chunks(project_root: Path, index_config: dict[str, object]) -> list[dict] | None:
    chunks_path = project_root / str(index_config.get("chunks_path", ""))
    try:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        logger.warning("BookQA chunk metadata is unavailable.")
        return None

    required_fields = ("text", "chunk_id", "parent_id", "page_number")
    if (
        not isinstance(chunks, list)
        or not chunks
        or not all(
            isinstance(chunk, dict) and all(field in chunk for field in required_fields)
            for chunk in chunks
        )
    ):
        logger.warning("BookQA chunk metadata is empty or invalid.")
        return None
    try:
        for chunk in chunks:
            int(chunk["page_number"])
    except (TypeError, ValueError):
        logger.warning("BookQA chunk metadata contains invalid page numbers.")
        return None
    return chunks


def _check_vector_database(
    persist_directory: Path,
    collection_name: str,
) -> tuple[HealthState, int]:
    if not (persist_directory / "chroma.sqlite3").is_file():
        return "unavailable", 0
    try:
        collection = chromadb.PersistentClient(path=str(persist_directory)).get_collection(
            collection_name
        )
        count = collection.count()
    except (
        chromadb.errors.ChromaError,
        OSError,
        sqlite3.Error,
        RuntimeError,
        ValueError,
    ):
        return "unavailable", 0
    return ("ready", count) if count > 0 else ("unavailable", 0)


def initialize_backend(settings: APISettings) -> BackendRuntime:
    """Initialize existing local models and index without downloading or indexing data."""
    root = settings.project_root
    rag_config = _read_optional_yaml(root / "configs" / "rag.yaml")
    embedding_config = _read_optional_yaml(root / "configs" / "embedding.yaml")
    index_config = _read_optional_yaml(root / "configs" / "index.yaml")

    configured_provider = str((rag_config or {}).get("provider", "ollama")).lower()
    model_name = settings.ollama_model or str((rag_config or {}).get("model", "qwen3.5:2b"))
    ollama_base_url = settings.ollama_base_url or str(
        (rag_config or {}).get("base_url") or "http://127.0.0.1:11434"
    )
    if configured_provider != "ollama":
        ollama_health: HealthState = "not_checked"
        model_health: HealthState = "unavailable"
    else:
        ollama_health, model_health = _check_ollama(ollama_base_url, model_name)

    persist_directory: Path | None = None
    collection_name: str | None = None
    chunks: list[dict] | None = None
    if index_config is None:
        vector_health: HealthState = "unavailable"
    else:
        persist_directory = root / str(index_config.get("persist_directory", ""))
        collection_name = str(index_config.get("collection_name", ""))
        vector_health, _ = _check_vector_database(persist_directory, collection_name)
        chunks = _load_chunks(root, index_config)

    embedding_model = None
    if embedding_config is None:
        embedding_health: HealthState = "unavailable"
    else:
        embedding_options = dict(embedding_config)
        if settings.embedding_device:
            embedding_options["device"] = settings.embedding_device
        device = str(embedding_options.get("device", "cpu"))
        if device.startswith("cuda") and not torch.cuda.is_available():
            embedding_options["device"] = "cpu"
        embedding_options["local_files_only"] = True
        try:
            embedding_model = create_embedding_model(**embedding_options)
        except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
            logger.warning("BookQA embedding initialization failed (%s).", type(exc).__name__)
            embedding_health = "unavailable"
        else:
            embedding_health = "ready"

    authentication_health: HealthState = "ready" if settings.api_key is not None else "unavailable"
    pipeline: BookQAPipeline | None = None
    pipeline_health: HealthState = "unavailable"
    required_states = (
        ollama_health,
        model_health,
        embedding_health,
        vector_health,
    )
    if (
        all(state == "ready" for state in required_states)
        and embedding_model is not None
        and persist_directory is not None
        and collection_name
        and chunks is not None
        and rag_config is not None
        and configured_provider == "ollama"
    ):
        try:
            vector_store = create_vector_store(
                embedding_model=embedding_model,
                persist_directory=persist_directory,
                collection_name=collection_name,
            )
            retriever = HybridRetriever(
                vector_store=vector_store,
                chunks=chunks,
                semantic_k=int(rag_config["semantic_k"]),
                bm25_k=int(rag_config["bm25_k"]),
            )
            chat_model = create_chat_model(
                provider="ollama",
                model=model_name,
                temperature=float(rag_config["temperature"]),
                base_url=settings.ollama_base_url or rag_config.get("base_url"),
            )
            pipeline = BookQAPipeline(
                retriever=retriever,
                chat_model=chat_model,
                max_context_characters=int(rag_config["max_context_characters"]),
                minimum_retrieval_results=int(rag_config["minimum_retrieval_results"]),
                min_semantic_relevance=float(rag_config["min_semantic_relevance"]),
                min_bm25_query_coverage=float(rag_config["min_bm25_query_coverage"]),
            )
        except (OSError, RuntimeError, ValueError, TypeError, ImportError, KeyError) as exc:
            logger.warning("BookQA RAG pipeline initialization failed (%s).", type(exc).__name__)
        else:
            pipeline_health = "ready"

    return BackendRuntime(
        pipeline=pipeline,
        health=RuntimeHealth(
            authentication=authentication_health,
            ollama_server=ollama_health,
            configured_model=model_health,
            embedding_model=embedding_health,
            vector_database=vector_health,
            rag_pipeline=pipeline_health,
        ),
    )
