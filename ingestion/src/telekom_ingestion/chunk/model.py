"""What the chunker returns."""

from dataclasses import dataclass
from typing import Literal

from telekom_docs.model import Audience, Language

# The same list as the CHECK of kb.chunks.strategy.
Strategy = Literal["fixed", "recursive", "contextual"]


class ChunkError(ValueError):
    """A document cannot be cut within the token limit."""


@dataclass(frozen=True)
class Chunk:
    """One row of kb.chunks without its embedding. (doc_id, version) is the unique key of
    kb.documents; the numeric document_id exists only once the document is stored."""

    doc_id: str
    version: int
    strategy: Strategy
    chunk_index: int
    text: str
    token_count: int
    language: Language
    audience: Audience
    tenant_id: str | None
