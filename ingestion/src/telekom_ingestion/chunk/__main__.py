"""`python -m telekom_ingestion.chunk <manifest>` (make chunk): cut every document with each
strategy and write statistics and one example to ingestion/chunked. Writes nothing to the
database."""

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from telekom_ingestion.chunk.model import Chunk, Strategy
from telekom_ingestion.chunk.strategies import chunk_document
from telekom_ingestion.config import ChunkSettings
from telekom_ingestion.parse.corpus import ParseError, parse_corpus
from telekom_ingestion.parse.model import ParsedDocument

# A constant and not an argument, because the folder is deleted on every run.
OUT_DIR = Path(__file__).resolve().parents[3] / "chunked"
# Over 300 tokens, with four sections and two tables: the strategies cut it differently.
EXAMPLE_DOC_ID = "roaming-zones"


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk the knowledge base documents")
    parser.add_argument("manifest", type=Path)
    try:
        documents = parse_corpus(parser.parse_args().manifest).documents
        shutil.rmtree(OUT_DIR, ignore_errors=True)
        table = write_output(documents, ChunkSettings(), OUT_DIR)
    except (ParseError, OSError, ValueError) as exc:  # ValueError: manifest, settings, ChunkError
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{table}\nwrote {OUT_DIR / 'summary.md'} and example.md")
    return 0


def write_output(
    documents: Sequence[ParsedDocument], settings: ChunkSettings, out_dir: Path
) -> str:
    """Write summary.md and example.md, and return the table of the summary."""
    chunks = {
        strategy: [chunk for doc in documents for chunk in chunk_document(doc, strategy, settings)]
        for strategy in get_args(Strategy)
    }
    table = _table(chunks)
    example = next(doc for doc in documents if doc.meta.doc_id == EXAMPLE_DOC_ID)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(
        f"# Chunks\n\n{len(documents)} documents, at most {settings.max_tokens} tokens per chunk, "
        f"overlap of fixed: {settings.overlap_tokens} tokens.\n\n{table}\n",
        encoding="utf-8",
    )
    (out_dir / "example.md").write_text(_example(example, settings), encoding="utf-8")
    return table


def _table(chunks: dict[Strategy, list[Chunk]]) -> str:
    rows = ["| Strategy | Chunks | Min | Average | Max |", "| --- | --- | --- | --- | --- |"]
    for strategy, items in chunks.items():
        counts = [chunk.token_count for chunk in items]
        rows.append(
            f"| {strategy} | {len(counts)} | {min(counts)} "
            f"| {sum(counts) / len(counts):.0f} | {max(counts)} |"
        )
    return "\n".join(rows)


def _example(document: ParsedDocument, settings: ChunkSettings) -> str:
    """The chunks in code blocks, so that their own headings and tables show as plain text."""
    parts = [f"# {document.meta.source_path} cut three ways"]
    for strategy in get_args(Strategy):
        parts.append(f"## {strategy}")
        for chunk in chunk_document(document, strategy, settings):
            parts.append(f"Chunk {chunk.chunk_index}, {chunk.token_count} tokens")
            parts.append(f"````text\n{chunk.text}\n````")
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    sys.exit(main())
