"""Settings from environment variables, and the one place that picks a concrete LLMProvider or
opens a database connection."""

from typing import Literal, Self, assert_never

import psycopg
from pydantic import Field, PositiveFloat, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_service.llm.ollama import OllamaProvider
from ai_service.llm.provider import LLMProvider


class Settings(BaseSettings):
    """Read from the process environment only. `.env` is loaded by `uv run --env-file .env`
    (see the Makefile), so there is a single way configuration gets in."""

    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = "llama3.1:8b"
    # str, not HttpUrl: HttpUrl normalises to a trailing "/", and the provider appends "/v1".
    ollama_base_url: str = "http://localhost:11434"
    # Seconds to open the connection to the model server.
    llm_connect_timeout_s: PositiveFloat = 5.0
    # Seconds to wait for the next bytes of a response: the longest pause in a stream, and for a
    # call that does not stream (structured output) the whole generation, as nothing comes before.
    llm_read_timeout_s: PositiveFloat = 120.0
    # Tokens the model sees per call, prompt and answer together. Must match the context length
    # Ollama runs the model with: its OpenAI-compatible /v1 API cannot set it per request.
    llm_context_window: PositiveInt = 4096
    # Longest answer. Sent as max_tokens and reserved out of the window, so the history is trimmed
    # to llm_context_window - llm_max_output_tokens.
    llm_max_output_tokens: PositiveInt = 1024
    # Hosted model the chat CLI prices the conversation on: a key in ai_service/llm/pricing.toml.
    llm_cost_reference_model: str = "meta.llama3-1-8b-instruct-v1:0"
    # Version of the support system prompt: prompts/support_<version>.md. Checked by load_prompt.
    prompt_version: str = "v1"
    # Version of the intent router prompt: prompts/router_<version>.md. Checked by load_prompt.
    router_prompt_version: str = "v1"

    @model_validator(mode="after")
    def _output_leaves_room_for_input(self) -> Self:
        if self.llm_max_output_tokens >= self.llm_context_window:
            raise ValueError(
                "LLM_MAX_OUTPUT_TOKENS must be smaller than LLM_CONTEXT_WINDOW, "
                "or no room is left for the prompt"
            )
        return self


def get_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.llm_model,
            connect_timeout_s=settings.llm_connect_timeout_s,
            read_timeout_s=settings.llm_read_timeout_s,
        )
    # Unreachable while the Literal has one value; a type checker flags this line as soon as a
    # new provider is added to the Literal without a branch above.
    assert_never(settings.llm_provider)


class DatabaseSettings(BaseSettings):
    """Postgres connection, from the same POSTGRES_* variables as docker-compose and make seed.
    Separate from Settings, so commands that need no database (make prompt-check, make router-eval)
    do not require these variables."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "127.0.0.1"
    port: PositiveInt = 5432
    user: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)  # SecretStr: shown as ********** in reprs and logs
    db: str = Field(min_length=1)


def connect_db(settings: DatabaseSettings) -> psycopg.Connection:
    """A read-only connection for the tools.

    - autocommit: every query is its own transaction, so none stays open between tool calls.
    - default_transaction_read_only: Postgres rejects every write on this session, including the
      single-statement transactions of autocommit (psycopg's own read_only applies only to the
      transactions it opens with BEGIN, which autocommit skips). It is a guard against mistakes, not
      a security boundary: a session may SET it back. That needs a role with only SELECT grants."""
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password.get_secret_value(),
        dbname=settings.db,
        autocommit=True,
        options="-c default_transaction_read_only=on",
    )
