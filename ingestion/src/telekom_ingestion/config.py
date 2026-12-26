"""Postgres connection settings of the ingestion package."""

from pydantic import Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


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
