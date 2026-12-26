"""Writing the docs folder: files, manifest, and cleaning up after an earlier run."""

from datetime import date
from pathlib import Path

import yaml
from telekom_docs.build import write_docs
from telekom_docs.content import Doc
from telekom_docs.model import DocMeta, load_manifest


def make_doc(doc_id: str) -> Doc:
    meta = DocMeta(
        doc_id=doc_id,
        title="Наслов",
        language="mk",
        category="faq",
        version=1,
        effective_date=date(2025, 12, 1),
        audience="public",
        tenant_id=None,
        source_path=f"faq/{doc_id}-v1.md",
    )
    return Doc(meta, "Текст.", near_duplicate_of="other")


def files_in(folder: Path) -> set[str]:
    return {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}


def test_writes_the_files_and_a_manifest_that_loads(tmp_path: Path) -> None:
    docs = (make_doc("one"), make_doc("two"))
    write_docs(docs, tmp_path)
    assert files_in(tmp_path) == {"manifest.yaml", "faq/one-v1.md", "faq/two-v1.md"}
    assert (tmp_path / "faq/one-v1.md").read_text(encoding="utf-8") == "# Наслов\n\nТекст.\n"
    assert load_manifest(tmp_path / "manifest.yaml") == tuple(doc.meta for doc in docs)


def test_manifest_is_readable_and_does_not_reveal_planted_cases(tmp_path: Path) -> None:
    write_docs([make_doc("one")], tmp_path)
    text = (tmp_path / "manifest.yaml").read_text(encoding="utf-8")
    assert "title: Наслов" in text
    assert "duplicate" not in text


def test_rerun_removes_dropped_documents_and_nothing_else(tmp_path: Path) -> None:
    write_docs([make_doc("one"), make_doc("two")], tmp_path)
    (tmp_path / "faq/my-notes.md").write_text("mine", encoding="utf-8")
    write_docs([make_doc("two")], tmp_path)
    assert files_in(tmp_path) == {"manifest.yaml", "faq/two-v1.md", "faq/my-notes.md"}


def test_rerun_never_deletes_outside_the_folder(tmp_path: Path) -> None:
    outside = tmp_path / "keep.md"
    outside.write_text("keep", encoding="utf-8")
    out_dir = tmp_path / "docs"
    out_dir.mkdir()
    manifest = {"documents": [{"source_path": "../keep.md"}]}
    (out_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    write_docs([make_doc("one")], out_dir)
    assert outside.exists()
