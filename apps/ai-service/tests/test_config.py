"""Settings from the environment and the provider factory."""

import pytest
from ai_service.config import Settings, get_provider
from ai_service.llm.ollama import OllamaProvider
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate from whatever the developer's shell or `uv run --env-file` exported."""
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    settings = Settings()

    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "llama3.1:8b"
    assert settings.ollama_base_url == "http://localhost:11434"


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")

    settings = Settings()

    assert settings.llm_model == "qwen3:8b"
    assert settings.ollama_base_url == "http://host.docker.internal:11434"


def test_rejects_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")

    with pytest.raises(ValidationError, match="llm_provider"):
        Settings()


def test_get_provider_builds_ollama_provider() -> None:
    assert isinstance(get_provider(Settings()), OllamaProvider)
