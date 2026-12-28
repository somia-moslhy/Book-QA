import os
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from bookqa.rag.llm import create_chat_model


def test_ollama_is_default_and_accepts_base_url() -> None:
    chat_ollama = Mock()
    ollama_module = ModuleType("langchain_ollama")
    ollama_module.ChatOllama = chat_ollama

    with patch.dict(sys.modules, {"langchain_ollama": ollama_module}):
        result = create_chat_model(
            temperature=0.2,
            base_url="http://localhost:11434",
        )

    assert result is chat_ollama.return_value
    chat_ollama.assert_called_once_with(
        model="qwen3.5:2b",
        temperature=0.2,
        reasoning=False,
        base_url="http://localhost:11434",
    )


def test_ollama_does_not_require_openai_api_key() -> None:
    chat_ollama = Mock()
    ollama_module = ModuleType("langchain_ollama")
    ollama_module.ChatOllama = chat_ollama

    with (
        patch.dict(sys.modules, {"langchain_ollama": ollama_module}),
        patch.dict(os.environ, {}, clear=True),
    ):
        create_chat_model(provider="ollama", model="local-model")

    chat_ollama.assert_called_once_with(
        model="local-model",
        temperature=0.0,
        reasoning=False,
    )


def test_openai_provider_is_available_with_mocked_dependency() -> None:
    chat_openai = Mock()
    openai_module = ModuleType("langchain_openai")
    openai_module.ChatOpenAI = chat_openai

    with (
        patch.dict(sys.modules, {"langchain_openai": openai_module}),
        patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}),
    ):
        result = create_chat_model(
            provider="openai",
            model="test-model",
            temperature=0.1,
            base_url="https://api.example.test/v1",
        )

    assert result is chat_openai.return_value
    chat_openai.assert_called_once_with(
        model="test-model",
        temperature=0.1,
        base_url="https://api.example.test/v1",
    )


def test_unsupported_provider_has_clear_error() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_chat_model(provider="unknown", model="model")


def test_missing_ollama_dependency_has_clear_error() -> None:
    with patch.dict(sys.modules, {"langchain_ollama": None}):
        with pytest.raises(RuntimeError, match="langchain-ollama"):
            create_chat_model()
