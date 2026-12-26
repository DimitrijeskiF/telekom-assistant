"""Parse every document of a manifest and find duplicates."""

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from telekom_docs.model import DocMeta, load_manifest

from telekom_ingestion.parse.html import html_to_markdown
from telekom_ingestion.parse.model import ParsedDocument, Section
from telekom_ingestion.parse.normalize import mixed_script_words, normalize_markdown
from telekom_ingestion.parse.pdf import pdf_to_markdown
from telekom_ingestion.parse.sections import count_tables, split_sections


class ParseError(RuntimeError):
    """A file of the manifest is missing or cannot be read."""


@dataclass(frozen=True)
class Duplicate:
    document: ParsedDocument
    original: ParsedDocument  # the earlier document with the same content_hash
    dropped: bool


@dataclass(frozen=True)
class Corpus:
    documents: tuple[ParsedDocument, ...]  # without the dropped duplicates
    duplicates: tuple[Duplicate, ...]


def parse_corpus(manifest: Path) -> Corpus:
    """All documents of the manifest, in its order. source_path is relative to its folder."""
    return find_duplicates(
        [parse_document(meta, manifest.parent) for meta in load_manifest(manifest)]
    )


def parse_document(meta: DocMeta, docs_dir: Path) -> ParsedDocument:
    try:
        markdown, warnings = _to_markdown(meta, (docs_dir / meta.source_path).read_bytes())
    except Exception as exc:  # whatever a broken file raises in a library, name the file
        raise ParseError(f"cannot parse {meta.source_path}: {type(exc).__name__}: {exc}") from exc
    text = normalize_markdown(markdown)
    sections = split_sections(text, meta.title)
    return ParsedDocument(
        meta=meta,
        text=text,
        sections=sections,
        table_count=count_tables(text),
        content_hash=hashlib.sha256(text.encode()).hexdigest(),
        warnings=(*warnings, *_mixed_script_warnings(sections)),
    )


def find_duplicates(documents: Iterable[ParsedDocument]) -> Corpus:
    """Report every document with the text of an earlier one, and drop it if nobody can miss it.

    It is kept when the earlier document has other readers (audience or tenant_id): only they would
    still find the text. It is also kept when it is another version of the same
    document: if version 3 goes back to the text of version 1, dropping it would leave version 2 as
    the current one."""
    kept: list[ParsedDocument] = []
    duplicates = []
    for document in documents:
        same_text = [other for other in kept if other.content_hash == document.content_hash]
        replaceable = [other for other in same_text if _can_replace(other, document)]
        if same_text:
            original = (replaceable or same_text)[0]
            duplicates.append(Duplicate(document, original, dropped=bool(replaceable)))
        if not replaceable:
            kept.append(document)
    return Corpus(tuple(kept), tuple(duplicates))


def _can_replace(original: ParsedDocument, duplicate: ParsedDocument) -> bool:
    first, second = original.meta, duplicate.meta
    return (
        first.doc_id != second.doc_id
        and first.audience == second.audience
        and first.tenant_id == second.tenant_id
    )


def _to_markdown(meta: DocMeta, content: bytes) -> tuple[str, tuple[str, ...]]:
    match PurePosixPath(meta.source_path).suffix:
        case ".md":
            return content.decode("utf-8"), ()
        case ".html":
            return html_to_markdown(content), ()
        case ".pdf":
            return pdf_to_markdown(content)
        case suffix:
            raise ValueError(f"no parser for {suffix}")


def _mixed_script_warnings(sections: Sequence[Section]) -> list[str]:
    warnings = []
    reported: set[tuple[str, ...]] = set()  # headings: each is in the path of several sections
    for section in sections:
        path = section.heading_path
        texts = [section.text]
        for depth in range(1, len(path) + 1):
            if path[:depth] not in reported:
                reported.add(path[:depth])
                texts.append(path[depth - 1])
        warnings += [
            f'mixed Cyrillic and Latin letters in "{word}" ({" > ".join(path)})'
            for word in mixed_script_words("\n".join(texts))
        ]
    return warnings
