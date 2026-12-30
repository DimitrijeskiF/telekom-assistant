"""The query format of each embedding model, from models.toml."""

import tomllib
from importlib.resources import files
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class UnknownModelError(ValueError):
    """models.toml has no entry for the model."""


class QueryFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query: Annotated[str, Field(pattern=r"\{query\}")]

    def apply(self, question: str) -> str:
        # Not str.format: it would also read braces of the template that are not {query}.
        return self.query.replace("{query}", question)


class _FormatTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, QueryFormat]


def load_query_formats() -> dict[str, QueryFormat]:
    text = files("telekom_ingestion.embed").joinpath("models.toml").read_text(encoding="utf-8")
    return _FormatTable.model_validate(tomllib.loads(text)).models


def query_format(model: str) -> QueryFormat:
    """The format of an Ollama model name, with or without a tag ("qwen3-embedding:0.6b")."""
    formats = load_query_formats()
    name = model.split(":")[0]
    if name not in formats:
        raise UnknownModelError(
            f"no query format for {name}: add it to models.toml from its model card "
            f"(known: {', '.join(formats)})"
        )
    return formats[name]
