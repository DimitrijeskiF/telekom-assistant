"""The questions with the documents that answer them (evals/golden)."""

from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from telekom_docs.model import DocMeta, Language

Script = Literal["cyrillic", "latin"]


class GoldenItem(BaseModel):
    # extra="forbid": a misspelt key in the YAML fails loudly instead of being ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Annotated[str, Field(min_length=1)]
    question: Annotated[str, Field(min_length=1)]
    language: Language
    script: Script  # of the question: Macedonian is also typed in Latin letters
    expected_doc_ids: Annotated[tuple[str, ...], Field(min_length=1)]  # any of them is a hit
    note: str | None = None


class _GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: Annotated[list[GoldenItem], Field(min_length=1)]

    @field_validator("items")
    @classmethod
    def _ids_are_unique(cls, items: list[GoldenItem]) -> list[GoldenItem]:
        duplicates = [id_ for id_, count in Counter(item.id for item in items).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate item ids: {', '.join(duplicates)}")
        return items


def parse_golden(yaml_text: str) -> list[GoldenItem]:
    """Raises yaml.YAMLError or pydantic.ValidationError."""
    return _GoldenSet.model_validate(yaml.safe_load(yaml_text)).items


def check_doc_ids(items: Sequence[GoldenItem], documents: Sequence[DocMeta]) -> None:
    """Raise a ValueError that lists every expected document that does not exist, and every question
    that no public document answers: only public ones are searched, so it would always be a miss."""
    known = {doc.doc_id for doc in documents}
    public = {doc.doc_id for doc in documents if doc.audience == "public"}
    problems = []
    for item in items:
        unknown = [doc_id for doc_id in item.expected_doc_ids if doc_id not in known]
        if unknown:
            problems.append(f"{item.id}: {', '.join(unknown)} not in the manifest")
        elif public.isdisjoint(item.expected_doc_ids):
            problems.append(f"{item.id}: no expected document is public")
    if problems:
        raise ValueError("wrong expected_doc_ids:\n" + "\n".join(f"  {line}" for line in problems))
