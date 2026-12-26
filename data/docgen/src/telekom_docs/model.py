"""The metadata of one knowledge base document, as stored in data/docs/manifest.yaml."""

from collections import Counter
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Language = Literal["mk", "en", "sq"]
Category = Literal["tariffs", "roaming", "faq", "troubleshooting", "stores", "b2b"]
Audience = Literal["public", "b2b"]

SUFFIXES = (".md", ".html", ".pdf")


class DocMeta(BaseModel):
    """doc_id names the logical document and (doc_id, version) one file. The current version is
    the one with the latest effective_date."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
    title: Annotated[str, Field(min_length=1)]
    language: Language
    category: Category
    version: Annotated[int, Field(ge=1)]
    effective_date: date
    audience: Audience
    # The same ids as billing.plans.tenant_id. Set: only this business customer may see the
    # document. None: everyone in `audience` may.
    tenant_id: Annotated[str, Field(pattern=r"^b2b-[a-z0-9-]+$")] | None
    source_path: str  # relative to the folder of the manifest

    @field_validator("source_path")
    @classmethod
    def _stays_inside_the_docs_folder(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("source_path must be relative and stay inside the docs folder")
        if path.suffix not in SUFFIXES:
            raise ValueError(f"source_path must end in one of {', '.join(SUFFIXES)}")
        return value

    @model_validator(mode="after")
    def _tenant_documents_are_b2b(self) -> Self:
        if self.tenant_id is not None and self.audience != "b2b":
            raise ValueError("tenant_id needs audience b2b")
        return self


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: tuple[DocMeta, ...]

    @model_validator(mode="after")
    def _entries_are_unique(self) -> Self:
        versions = Counter((doc.doc_id, doc.version) for doc in self.documents)
        paths = Counter(doc.source_path for doc in self.documents)
        repeated = [key for counts in (versions, paths) for key, n in counts.items() if n > 1]
        if repeated:
            raise ValueError(f"duplicate manifest entries: {repeated}")
        return self


def load_manifest(path: Path) -> tuple[DocMeta, ...]:
    return Manifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))).documents
