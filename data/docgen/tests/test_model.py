"""Validation rules of one manifest entry and of the manifest as a whole."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from telekom_docs.model import DocMeta, load_manifest

ENTRY = {
    "doc_id": "tariff-smart",
    "title": "Тарифа Smart",
    "language": "mk",
    "category": "tariffs",
    "version": 2,
    "effective_date": "2025-12-01",
    "audience": "public",
    "tenant_id": None,
    "source_path": "tariffs/tariff-smart-v2.md",
}


def test_valid_entry() -> None:
    meta = DocMeta.model_validate(ENTRY)
    assert (meta.doc_id, meta.version) == ("tariff-smart", 2)
    assert meta.effective_date.isoformat() == "2025-12-01"


@pytest.mark.parametrize(
    "change",
    [
        {"doc_id": "Tariff Smart"},
        {"title": ""},
        {"language": "de"},
        {"category": "promo"},
        {"version": 0},
        {"effective_date": "soon"},
        {"audience": "private"},
        {"source_path": "../secrets.md"},
        {"source_path": "/etc/passwd.md"},
        {"source_path": "tariffs/tariff-smart.docx"},
        {"unknown_field": 1},
    ],
    ids=lambda change: "-".join(f"{key}={value}" for key, value in change.items()),
)
def test_invalid_entry_is_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DocMeta.model_validate(ENTRY | change)


def test_tenant_document_cannot_be_public() -> None:
    # A company's contract marked public would be shown to everyone.
    with pytest.raises(ValidationError, match="tenant_id needs audience b2b"):
        DocMeta.model_validate(ENTRY | {"tenant_id": "b2b-vardar-logistika"})


def write_manifest(tmp_path: Path, *entries: dict[str, object]) -> Path:
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump({"documents": list(entries)}), encoding="utf-8")
    return path


def test_load_manifest_accepts_two_versions_of_one_document(tmp_path: Path) -> None:
    old = ENTRY | {"version": 1, "source_path": "tariffs/tariff-smart-v1.md"}
    docs = load_manifest(write_manifest(tmp_path, old, ENTRY))
    assert [doc.version for doc in docs] == [1, 2]


def test_load_manifest_rejects_a_repeated_version(tmp_path: Path) -> None:
    other_file = ENTRY | {"source_path": "tariffs/other.md"}
    with pytest.raises(ValidationError, match="duplicate"):
        load_manifest(write_manifest(tmp_path, ENTRY, other_file))


def test_load_manifest_rejects_two_entries_for_one_file(tmp_path: Path) -> None:
    other_doc = ENTRY | {"doc_id": "tariff-plus"}
    with pytest.raises(ValidationError, match="duplicate"):
        load_manifest(write_manifest(tmp_path, ENTRY, other_doc))
