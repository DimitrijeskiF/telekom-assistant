"""What the parser returns. The metadata is DocMeta from telekom_docs, as in the manifest."""

from dataclasses import dataclass

from telekom_docs.model import DocMeta


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]  # from the document title down, e.g. ("Max", "Roaming")
    text: str  # Markdown without the heading; tables are Markdown tables


@dataclass(frozen=True)
class ParsedDocument:
    meta: DocMeta
    text: str  # the whole document as normalized Markdown
    sections: tuple[Section, ...]
    table_count: int
    content_hash: str  # SHA-256 of `text`, in hex
    warnings: tuple[str, ...]
