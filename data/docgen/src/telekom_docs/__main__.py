"""`python -m telekom_docs` (make docs): regenerate data/docs from data/docgen/content."""

import sys
from collections import Counter
from pathlib import Path

from telekom_seed.generate import generate

from telekom_docs.build import write_docs
from telekom_docs.content import CONTENT_DIR, ContentError, load_docs

DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"  # data/docs


def main() -> int:
    try:
        docs = load_docs(CONTENT_DIR, generate())
    except ContentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_docs(docs, DOCS_DIR)

    languages = Counter(doc.meta.language for doc in docs)
    formats = Counter(doc.meta.source_path.rsplit(".", 1)[1] for doc in docs)
    print(f"wrote {len(docs)} documents to {DOCS_DIR}")
    for label, counts in (("languages", languages), ("formats", formats)):
        print(f"{label}: " + ", ".join(f"{name} {n}" for name, n in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
