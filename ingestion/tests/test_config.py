"""Connection settings of the migrations. No database needed."""

import pytest
from pydantic import ValidationError
from sqlalchemy import make_url
from telekom_ingestion.config import DatabaseSettings, database_url


@pytest.fixture(autouse=True)
def postgres_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HOST", "PORT"):
        monkeypatch.delenv(f"POSTGRES_{name}", raising=False)
    monkeypatch.setenv("POSTGRES_USER", "telekom")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/word")
    monkeypatch.setenv("POSTGRES_DB", "kb_db")


def test_url_uses_psycopg_and_the_default_host_and_port() -> None:
    url = database_url(DatabaseSettings())
    assert url.drivername == "postgresql+psycopg"
    assert (url.host, url.port, url.username, url.database) == (
        "127.0.0.1",
        5432,
        "telekom",
        "kb_db",
    )


def test_special_characters_in_the_password_survive_the_url() -> None:
    rendered = database_url(DatabaseSettings()).render_as_string(hide_password=False)
    parsed = make_url(rendered)
    assert parsed.password == "p@ss/word"  # noqa: S105 (a made-up test value)
    assert parsed.host == "127.0.0.1"


@pytest.mark.parametrize("name", ["USER", "PASSWORD", "DB"])
def test_missing_setting_is_an_error(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.delenv(f"POSTGRES_{name}")
    with pytest.raises(ValidationError, match=name.lower()):
        DatabaseSettings()


def test_password_is_masked() -> None:
    settings = DatabaseSettings()
    assert "p@ss/word" not in repr(settings)
    assert "p@ss/word" not in str(database_url(settings))
