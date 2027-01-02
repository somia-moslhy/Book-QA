"""Environment-backed settings for the BookQA HTTP API."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

MAX_QUESTION_LENGTH = 5_000


def _positive_int(name: str, default: int, maximum: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}.")
    return value


def _positive_float(name: str, default: float, maximum: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be greater than 0 and at most {maximum}.")
    return value


@dataclass(frozen=True)
class APISettings:
    """Runtime settings that are safe to pass through application components."""

    project_root: Path
    api_key: str | None = field(repr=False)
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    embedding_device: str | None = None
    max_question_chars: int = 2_000
    max_request_body_bytes: int = 32_768
    max_requests_per_minute: int = 30
    max_concurrent_requests: int = 1
    inference_timeout_seconds: float = 120.0
    queue_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if self.api_key is not None and len(self.api_key) < 32:
            raise ValueError("API key must contain at least 32 characters.")
        if not 1 <= self.max_question_chars <= MAX_QUESTION_LENGTH:
            raise ValueError(f"max_question_chars must be between 1 and {MAX_QUESTION_LENGTH}.")
        if self.max_request_body_bytes <= 0:
            raise ValueError("max_request_body_bytes must be positive.")
        if self.max_requests_per_minute <= 0:
            raise ValueError("max_requests_per_minute must be positive.")
        if self.max_concurrent_requests <= 0:
            raise ValueError("max_concurrent_requests must be positive.")
        if not 0 < self.inference_timeout_seconds <= 3_600:
            raise ValueError("inference_timeout_seconds must be greater than 0 and at most 3600.")
        if not 0 < self.queue_timeout_seconds <= 300:
            raise ValueError("queue_timeout_seconds must be greater than 0 and at most 300.")

    @classmethod
    def from_env(cls) -> "APISettings":
        """Read and validate API settings without loading a dotenv file."""
        api_key = os.getenv("BOOKQA_API_KEY", "").strip() or None
        if api_key is not None and len(api_key) < 32:
            raise ValueError("BOOKQA_API_KEY must contain at least 32 characters.")

        project_root_value = os.getenv("BOOKQA_PROJECT_ROOT")
        project_root = (
            Path(project_root_value).expanduser().resolve()
            if project_root_value
            else Path(__file__).resolve().parents[3]
        )
        ollama_base_url = os.getenv("BOOKQA_OLLAMA_BASE_URL", "").strip() or None
        ollama_model = os.getenv("BOOKQA_OLLAMA_MODEL", "").strip() or None
        embedding_device = os.getenv("BOOKQA_EMBEDDING_DEVICE", "").strip() or None

        return cls(
            project_root=project_root,
            api_key=api_key,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            embedding_device=embedding_device,
            max_question_chars=_positive_int(
                "BOOKQA_MAX_QUESTION_CHARS",
                default=2_000,
                maximum=MAX_QUESTION_LENGTH,
            ),
            max_request_body_bytes=_positive_int(
                "BOOKQA_MAX_REQUEST_BODY_BYTES",
                default=32_768,
                maximum=1_048_576,
            ),
            max_requests_per_minute=_positive_int(
                "BOOKQA_MAX_REQUESTS_PER_MINUTE",
                default=30,
                maximum=100_000,
            ),
            max_concurrent_requests=_positive_int(
                "BOOKQA_MAX_CONCURRENT_REQUESTS",
                default=1,
                maximum=256,
            ),
            inference_timeout_seconds=_positive_float(
                "BOOKQA_INFERENCE_TIMEOUT_SECONDS",
                default=120.0,
                maximum=3_600.0,
            ),
            queue_timeout_seconds=_positive_float(
                "BOOKQA_QUEUE_TIMEOUT_SECONDS",
                default=5.0,
                maximum=300.0,
            ),
        )
