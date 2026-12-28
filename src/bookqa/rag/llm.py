import os

from langchain_core.language_models.chat_models import BaseChatModel


def create_chat_model(
    provider: str = "ollama",
    model: str = "qwen3.5:2b",
    temperature: float = 0.0,
    base_url: str | None = None,
) -> BaseChatModel:
    """Create a configurable LangChain chat model."""
    provider = provider.strip().lower()

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError("Ollama support requires the langchain-ollama dependency.") from exc

        options: dict[str, str | float | bool] = {
            "model": model,
            "temperature": temperature,
            "reasoning": False,
        }
        if base_url is not None:
            options["base_url"] = base_url
        return ChatOllama(**options)

    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError("OpenAI support requires the langchain-openai dependency.") from exc

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for the OpenAI provider.")

        options: dict[str, str | float] = {
            "model": model,
            "temperature": temperature,
        }
        if base_url is not None:
            options["base_url"] = base_url
        return ChatOpenAI(**options)

    raise ValueError(f"Unsupported LLM provider: {provider}")
