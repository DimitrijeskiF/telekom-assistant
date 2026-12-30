"""Settings of the ingestion package from environment variables."""

from typing import Self

from pydantic import Field, NonNegativeInt, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class ChunkSettings(BaseSettings):
    """Chunk sizes, in tokens as telekom_tokens estimates them."""

    model_config = SettingsConfigDict(env_prefix="CHUNK_")

    # Most tokens of a chunk, including a repeated table header and the contextual prefix.
    max_tokens: PositiveInt = 300
    # Most tokens that a chunk of the fixed strategy repeats from the one before.
    overlap_tokens: NonNegativeInt = 50

    @model_validator(mode="after")
    def _overlap_leaves_room_for_new_text(self) -> Self:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        return self


class OllamaSettings(BaseSettings):
    """Where Ollama runs: the same variable as the AI service."""

    ollama_base_url: str = "http://localhost:11434"


class DatabaseSettings(BaseSettings):
    """From the same POSTGRES_* variables as docker-compose and make seed."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "127.0.0.1"
    port: PositiveInt = 5432
    user: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)  # SecretStr: shown as ********** in reprs and logs
    db: str = Field(min_length=1)


def database_url(settings: DatabaseSettings) -> URL:
    """A URL object, not a string: it escapes special characters and masks the password in str()."""
    return URL.create(
        "postgresql+psycopg",
        username=settings.user,
        password=settings.password.get_secret_value(),
        host=settings.host,
        port=settings.port,
        database=settings.db,
    )
