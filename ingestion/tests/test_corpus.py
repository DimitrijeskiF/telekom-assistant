"""The parser on the published knowledge base in data/docs, and the duplicate rules."""

import re
from pathlib import Path

import pytest
from telekom_docs.__main__ import DOCS_DIR
from telekom_docs.build import MANIFEST_FILE
from telekom_docs.content import CONTENT_DIR, Doc, load_docs
from telekom_docs.model import DocMeta
from telekom_ingestion.parse.__main__ import write_output
from telekom_ingestion.parse.corpus import (
    Corpus,
    ParseError,
    find_duplicates,
    parse_corpus,
    parse_document,
)
from telekom_ingestion.parse.model import ParsedDocument
from telekom_ingestion.parse.normalize import normalize_markdown
from telekom_seed.generate import Dataset, generate

GOLDEN_DIR = Path(__file__).parent / "golden"


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return parse_corpus(DOCS_DIR / MANIFEST_FILE)


@pytest.fixture(scope="module")
def data() -> Dataset:
    return generate()


@pytest.fixture(scope="module")
def sources(data: Dataset) -> dict[str, Doc]:
    return {doc.meta.source_path: doc for doc in load_docs(CONTENT_DIR, data)}


def make_document(folder: Path, name: str, content: str, **meta: object) -> ParsedDocument:
    (folder / name).write_text(content, encoding="utf-8")
    fields = {
        "doc_id": name.split(".")[0],
        "title": "Max",
        "language": "mk",
        "category": "tariffs",
        "version": 1,
        "effective_date": "2026-01-01",
        "audience": "public",
        "tenant_id": None,
        "source_path": name,
    }
    return parse_document(DocMeta.model_validate(fields | meta), folder)


# --- the published documents ---


@pytest.mark.parametrize(
    "source_path",
    [
        "b2b/b2b-custom-contracts-v1.md",
        "roaming/roaming-zone-world-v1.html",
        "roaming/roaming-zones-v1.pdf",
    ],
)
def test_golden(corpus: Corpus, source_path: str) -> None:
    (doc,) = [doc for doc in corpus.documents if doc.meta.source_path == source_path]
    golden = GOLDEN_DIR / f"{Path(source_path).stem}.md"
    assert f"{doc.text}\n" == golden.read_text(encoding="utf-8")


def test_every_document_is_parsed(corpus: Corpus) -> None:
    assert len(corpus.documents) == 80
    assert corpus.duplicates == ()


def test_known_warnings(corpus: Corpus) -> None:
    # "сè" is written with a Latin è (U+00E8) in the templates, not with the Cyrillic ѐ (U+0450).
    # Reported and not fixed: if the templates are corrected, this becomes empty.
    found = {doc.meta.source_path: doc.warnings for doc in corpus.documents if doc.warnings}
    word = 'mixed Cyrillic and Latin letters in "с\u00e8"'
    assert found == {
        "faq/faq-bill-status-v1.md": (f"{word} (Што значи статусот на сметката?)",),
        "faq/faq-payment-not-visible-v1.md": (
            f"{word} (Платив, а сметката с\u00e8 уште е неплатена)",
        ),
        "roaming/roaming-zone-region-v1.md": (f"{word} (Роаминг во регионот > Совет за патници)",),
    }


def test_parsed_text_equals_the_template(corpus: Corpus, sources: dict[str, Doc]) -> None:
    # Whatever the format, the parser gets back the Markdown that the document was rendered from:
    # every plan name, price and table, in order, and nothing of the page around it.
    for doc in corpus.documents:
        source = sources[doc.meta.source_path]
        expected = normalize_markdown(f"# {source.meta.title}\n\n{source.body}")
        assert doc.text == expected, doc.meta.source_path


@pytest.mark.parametrize("doc_id", ["plans-overview", "plans-overview-en"])
def test_plan_and_price_are_in_the_same_table_row(
    corpus: Corpus, data: Dataset, doc_id: str
) -> None:
    (doc,) = [doc for doc in corpus.documents if doc.meta.doc_id == doc_id]
    rows = {
        cells[0]: cells
        for line in doc.text.splitlines()
        if (cells := re.findall(r"[^|]+", line.replace(" | ", "|").strip("| ")))
    }
    for plan in (plan for plan in data.plans if plan.tenant_id is None):
        row = " ".join(rows[plan.name])
        for fact in (f"{plan.monthly_price} ", f"{plan.data_gb} GB", f"{plan.minutes} "):
            assert fact in row, plan.name


def test_every_section_path_starts_with_the_title(corpus: Corpus) -> None:
    for doc in corpus.documents:
        assert doc.sections, doc.meta.source_path
        assert {section.heading_path[0] for section in doc.sections} == {doc.meta.title}


# --- hash ---


def test_same_content_in_another_format_has_the_same_hash(tmp_path: Path) -> None:
    markdown = "# Max\n\nТекст.\n\n* a\n* b\n\n|x|y|\n|---|---|\n|1|2|\n"
    html = (
        "<nav>Menu</nav><h1>Max</h1><p>Текст.</p><ul><li>a</li><li>b</li></ul>"
        "<table><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    first = make_document(tmp_path, "a.md", markdown)
    second = make_document(tmp_path, "b.html", html)
    assert first.content_hash == second.content_hash
    assert re.fullmatch(r"[0-9a-f]{64}", first.content_hash)


def test_another_price_has_another_hash(tmp_path: Path) -> None:
    first = make_document(tmp_path, "a.md", "# Max\n\n649 ден.")
    second = make_document(tmp_path, "b.md", "# Max\n\n699 ден.")
    assert first.content_hash != second.content_hash


# --- warnings and errors ---


def test_mixed_script_word_is_reported_with_its_section_and_not_fixed(tmp_path: Path) -> None:
    doc = make_document(tmp_path, "a.md", "# Max\n\n## Цена\n\nТарифа Мax.")  # Cyrillic М
    assert doc.warnings == ('mixed Cyrillic and Latin letters in "Мax" (Max > Цена)',)
    assert "Мax" in doc.text


def test_mixed_script_word_in_a_heading_is_reported(tmp_path: Path) -> None:
    doc = make_document(tmp_path, "a.md", "# Max\n\n## Ценa\n\n### Месечна\n\nТекст.")  # Latin a
    assert doc.warnings == ('mixed Cyrillic and Latin letters in "Ценa" (Max > Ценa > Месечна)',)


@pytest.mark.parametrize(("name", "content"), [("a.pdf", "not a pdf"), ("a.md", None)])
def test_unreadable_file_is_named(tmp_path: Path, name: str, content: str | None) -> None:
    if content is None:
        (tmp_path / name).write_bytes(b"\xff\xfe\xff")
        meta = make_document(tmp_path, "ok.md", "# Max").meta.model_copy(
            update={"source_path": name}
        )
        with pytest.raises(ParseError, match=re.escape(name)):
            parse_document(meta, tmp_path)
    else:
        with pytest.raises(ParseError, match=re.escape(name)):
            make_document(tmp_path, name, content)


def test_missing_file_is_named(tmp_path: Path) -> None:
    meta = make_document(tmp_path, "a.md", "# Max").meta
    (tmp_path / "a.md").unlink()
    with pytest.raises(ParseError, match=r"a\.md"):
        parse_document(meta, tmp_path)


# --- duplicates ---

CONTRACT = {"audience": "b2b", "category": "b2b"}


def test_duplicate_for_the_same_readers_is_dropped(tmp_path: Path) -> None:
    first = make_document(tmp_path, "a.md", "# Max\n\ntext")
    second = make_document(tmp_path, "b.md", "# Max\n\n\ntext\n")
    result = find_duplicates([first, second])
    assert result.documents == (first,)
    (duplicate,) = result.duplicates
    assert (duplicate.document, duplicate.original, duplicate.dropped) == (second, first, True)


@pytest.mark.parametrize(
    ("first_meta", "second_meta"),
    [
        (CONTRACT | {"tenant_id": "b2b-one"}, CONTRACT | {"tenant_id": "b2b-two"}),
        (CONTRACT, {}),  # dropping the public page would hide it from everyone but companies
        ({"doc_id": "x", "version": 1}, {"doc_id": "x", "version": 3}),
    ],
)
def test_same_text_for_other_readers_or_versions_is_kept_and_reported(
    tmp_path: Path, first_meta: dict[str, object], second_meta: dict[str, object]
) -> None:
    first = make_document(tmp_path, "a.md", "# Max\n\ntext", **first_meta)
    second = make_document(tmp_path, "b.md", "# Max\n\ntext", **second_meta)
    result = find_duplicates([first, second])
    assert result.documents == (first, second)
    assert [(d.document, d.dropped) for d in result.duplicates] == [(second, False)]


# --- make parse ---


def test_output_has_one_file_per_document_and_a_summary(tmp_path: Path) -> None:
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    first = make_document(tmp_path, "a.md", f"# Max\n\nТарифа Мax\n\n## Цена\n\n{table}")
    second = make_document(tmp_path, "b.md", first.text)
    out = tmp_path / "out"
    write_output(find_duplicates([first, second]), out)
    assert (out / "a.md").read_text(encoding="utf-8") == first.text + "\n"
    assert not (out / "b.md").exists()
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert f"| a.md | 2 | 1 | 1 | {first.content_hash[:12]} |" in summary
    assert 'a.md: mixed Cyrillic and Latin letters in "Мax" (Max)' in summary
    assert "b.md: same text as a.md (dropped)" in summary
