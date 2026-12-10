"""Settings from the environment and the provider factory."""

import pytest
from ai_service.config import Settings, get_provider
from ai_service.llm.ollama import OllamaProvider
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate from whatever the developer's shell or `uv run --env-file` exported."""
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "OLLAMA_BASE_URL",
        "LLM_CONNECT_TIMEOUT_S",
        "LLM_READ_TIMEOUT_S",
        "LLM_CONTEXT_WINDOW",
        "LLM_MAX_OUTPUT_TOKENS",
        "LLM_COST_REFERENCE_MODEL",
        "PROMPT_VERSION",
        "ROUTER_PROMPT_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    settings = Settings()

    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "llama3.1:8b"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.llm_connect_timeout_s == 5.0
    assert settings.llm_read_timeout_s == 120.0
    assert settings.llm_context_window == 4096
    assert settings.llm_max_output_tokens == 1024
    assert settings.llm_cost_reference_model == "meta.llama3-1-8b-instruct-v1:0"
    assert settings.prompt_version == "v1"
    assert settings.router_prompt_version == "v1"


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("LLM_CONNECT_TIMEOUT_S", "2.5")
    monkeypatch.setenv("LLM_READ_TIMEOUT_S", "300")
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "8192")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "512")
    monkeypatch.setenv("LLM_COST_REFERENCE_MODEL", "some.hosted-model")
    monkeypatch.setenv("PROMPT_VERSION", "v2")
    monkeypatch.setenv("ROUTER_PROMPT_VERSION", "v3")

    settings = Settings()

    assert settings.llm_model == "qwen3:8b"
    assert settings.ollama_base_url == "http://host.docker.internal:11434"
    assert settings.llm_connect_timeout_s == 2.5
    assert settings.llm_read_timeout_s == 300.0
    assert settings.llm_context_window == 8192
    assert settings.llm_max_output_tokens == 512
    assert settings.llm_cost_reference_model == "some.hosted-model"
    assert settings.prompt_version == "v2"
    assert settings.router_prompt_version == "v3"


@pytest.mark.parametrize("max_output", ["4096", "5000"])
def test_rejects_output_that_leaves_no_room_for_input(
    monkeypatch: pytest.MonkeyPatch, max_output: str
) -> None:
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "4096")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", max_output)

    with pytest.raises(ValidationError, match="LLM_MAX_OUTPUT_TOKENS must be smaller"):
        Settings()


@pytest.mark.parametrize("name", ["LLM_CONTEXT_WINDOW", "LLM_MAX_OUTPUT_TOKENS"])
def test_rejects_non_positive_token_limits(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "0")

    with pytest.raises(ValidationError, match=name.lower()):
        Settings()


@pytest.mark.parametrize("name", ["LLM_CONNECT_TIMEOUT_S", "LLM_READ_TIMEOUT_S"])
def test_rejects_non_positive_timeouts(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "0")

    with pytest.raises(ValidationError, match=name.lower()):
        Settings()


def test_rejects_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")

    with pytest.raises(ValidationError, match="llm_provider"):
        Settings()


def test_get_provider_builds_ollama_provider() -> None:
    assert isinstance(get_provider(Settings()), OllamaProvider)
