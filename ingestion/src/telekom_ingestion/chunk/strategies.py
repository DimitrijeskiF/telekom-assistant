"""The three ways to cut a document. All are deterministic and none calls a model."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import assert_never

from telekom_tokens import estimate_tokens

from telekom_ingestion.chunk.model import Chunk, ChunkError, Strategy
from telekom_ingestion.chunk.split import fixed_units, pack, recursive_units
from telekom_ingestion.config import ChunkSettings
from telekom_ingestion.parse.model import ParsedDocument


def chunk_document(
    document: ParsedDocument, strategy: Strategy, settings: ChunkSettings
) -> tuple[Chunk, ...]:
    meta = document.meta
    try:
        texts = _cut(document, strategy, settings)
    except ChunkError as exc:
        raise ChunkError(f"cannot chunk {meta.source_path} ({strategy}): {exc}") from exc
    return tuple(
        Chunk(
            doc_id=meta.doc_id,
            version=meta.version,
            strategy=strategy,
            chunk_index=index,
            text=text,
            token_count=estimate_tokens(text),
            language=meta.language,
            audience=meta.audience,
            tenant_id=meta.tenant_id,
        )
        for index, text in enumerate(texts)
    )


def _cut(document: ParsedDocument, strategy: Strategy, settings: ChunkSettings) -> list[str]:
    match strategy:
        case "fixed":
            return pack(fixed_units(document.text), settings.max_tokens, settings.overlap_tokens)
        case "recursive":
            return [
                f"{part.headings}{part.text}".rstrip()
                for part in _section_parts(document, settings.max_tokens)
            ]
        case "contextual":
            return [
                f"{part.prefix}{part.text}".rstrip()
                for part in _section_parts(document, settings.max_tokens)
            ]
        case _:
            assert_never(strategy)


@dataclass(frozen=True)
class _Part:
    headings: str  # only on the first part of a section
    prefix: str
    text: str


def _section_parts(document: ParsedDocument, limit: int) -> Iterator[_Part]:
    """The sections, cut where they are too long. Room is reserved for the headings or the prefix,
    whichever is longer, so recursive and contextual cut at the same places and a comparison of the
    two measures only the prefix."""
    previous: tuple[str, ...] = ()
    for section in document.sections:
        path = section.heading_path
        prefix = f"{' › '.join(path)}:\n"
        headings = _new_headings(previous, path)
        previous = path
        room = limit - max(estimate_tokens(prefix), estimate_tokens(headings))
        if room < 0:
            raise ChunkError(f"the headings alone are over {limit} tokens: {prefix[:60]!r}")
        # A heading without text is still a chunk.
        texts = pack(recursive_units(section.text, room), room) or [""]
        for i, text in enumerate(texts):
            yield _Part(headings if i == 0 else "", prefix, text)


def _new_headings(previous: tuple[str, ...], path: tuple[str, ...]) -> str:
    """The headings of `path` that the section before did not have, and always the last one. So the
    title is kept when a subheading follows it directly."""
    known = 0
    while known < min(len(previous), len(path) - 1) and previous[known] == path[known]:
        known += 1
    return "".join(f"{'#' * (depth + 1)} {path[depth]}\n\n" for depth in range(known, len(path)))
