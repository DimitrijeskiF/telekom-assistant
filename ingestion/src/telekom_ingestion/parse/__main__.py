"""`python -m telekom_ingestion.parse <manifest>` (make parse): parse every document and write the
result to ingestion/parsed, to read it. Writes nothing to the database."""

import argparse
import shutil
import sys
from pathlib import Path

from telekom_ingestion.parse.corpus import Corpus, ParseError, parse_corpus

# A constant and not an argument, because the folder is deleted on every run.
OUT_DIR = Path(__file__).resolve().parents[3] / "parsed"


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse the knowledge base documents")
    parser.add_argument("manifest", type=Path)
    try:
        corpus = parse_corpus(parser.parse_args().manifest)
    except (ParseError, OSError, ValueError) as exc:  # ValueError: an invalid manifest
        print(f"error: {exc}", file=sys.stderr)
        return 1
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    write_output(corpus, OUT_DIR)
    print(f"{_totals(corpus)}\nwrote {OUT_DIR / 'summary.md'}")
    return 0


def write_output(corpus: Corpus, out_dir: Path) -> None:
    """One .md per kept document, at its source_path, and summary.md."""
    for doc in corpus.documents:
        path = (out_dir / doc.meta.source_path).with_suffix(".md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{doc.text}\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(_summary(corpus), encoding="utf-8")


def _totals(corpus: Corpus) -> str:
    dropped = sum(duplicate.dropped for duplicate in corpus.duplicates)
    return (
        f"{len(corpus.documents)} documents, "
        f"{sum(len(doc.sections) for doc in corpus.documents)} sections, "
        f"{sum(doc.table_count for doc in corpus.documents)} tables, "
        f"{sum(len(doc.warnings) for doc in corpus.documents)} warnings, "
        f"{len(corpus.duplicates)} duplicates ({dropped} dropped)"
    )


def _summary(corpus: Corpus) -> str:
    rows = [
        f"| {doc.meta.source_path} | {len(doc.sections)} | {doc.table_count} "
        f"| {len(doc.warnings)} | {doc.content_hash[:12]} |"
        for doc in corpus.documents
    ]
    warnings = [
        f"- {doc.meta.source_path}: {warning}"
        for doc in corpus.documents
        for warning in doc.warnings
    ]
    duplicates = [
        f"- {duplicate.document.meta.source_path}: same text as "
        f"{duplicate.original.meta.source_path} "
        f"({'dropped' if duplicate.dropped else 'kept: other readers or another version'})"
        for duplicate in corpus.duplicates
    ]
    return "\n".join(
        [
            "# Parsed documents",
            "",
            _totals(corpus),
            "",
            "| Document | Sections | Tables | Warnings | Hash |",
            "| --- | --- | --- | --- | --- |",
            *rows,
            "",
            "## Warnings",
            "",
            *(warnings or ["None."]),
            "",
            "## Duplicates",
            "",
            *(duplicates or ["None."]),
            "",
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
