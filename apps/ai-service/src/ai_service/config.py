"""Settings from environment variables, and the one place that picks a concrete LLMProvider."""

from typing import Literal, assert_never

from pydantic_settings import BaseSettings

from ai_service.llm.ollama import OllamaProvider
from ai_service.llm.provider import LLMProvider


class Settings(BaseSettings):
    """Read from the process environment only. `.env` is loaded by `uv run --env-file .env`
    (see the Makefile), so there is a single way configuration gets in."""

    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = "llama3.1:8b"
    # str, not HttpUrl: HttpUrl normalises to a trailing "/", and the provider appends "/v1".
    ollama_base_url: str = "http://localhost:11434"


def get_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "ollama":
        return OllamaProvider(base_url=settings.ollama_base_url, model=settings.llm_model)
    # Unreachable while the Literal has one value; a type checker flags this line as soon as a
    # new provider is added to the Literal without a branch above.
    assert_never(settings.llm_provider)
