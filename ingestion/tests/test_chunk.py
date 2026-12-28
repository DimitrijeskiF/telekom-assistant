"""The three chunking strategies, on the published knowledge base and on small made-up documents."""

import re
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError
from telekom_docs.__main__ import DOCS_DIR
from telekom_docs.build import MANIFEST_FILE
from telekom_docs.model import DocMeta
from telekom_ingestion.chunk.__main__ import write_output
from telekom_ingestion.chunk.model import Chunk, ChunkError, Strategy
from telekom_ingestion.chunk.strategies import chunk_document
from telekom_ingestion.config import ChunkSettings
from telekom_ingestion.parse.corpus import parse_corpus, parse_document
from telekom_ingestion.parse.model import ParsedDocument
from telekom_tokens import estimate_tokens

STRATEGIES: tuple[Strategy, ...] = get_args(Strategy)
# The defaults cut few of the published documents, so the rules are also checked with a small limit.
DEFAULT = ChunkSettings(max_tokens=300, overlap_tokens=50)
SMALL = ChunkSettings(max_tokens=100, overlap_tokens=20)

every_strategy = pytest.mark.parametrize("strategy", STRATEGIES)
every_size = pytest.mark.parametrize("settings", [DEFAULT, SMALL], ids=["default", "small"])


@pytest.fixture(scope="module")
def documents() -> tuple[ParsedDocument, ...]:
    return parse_corpus(DOCS_DIR / MANIFEST_FILE).documents


@pytest.fixture
def make(tmp_path: Path) -> "Maker":
    return Maker(tmp_path)


class Maker:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def __call__(self, content: str, **meta: object) -> ParsedDocument:
        (self.folder / "a.md").write_text(content, encoding="utf-8")
        fields = {
            "doc_id": "a",
            "title": "Max",
            "language": "mk",
            "category": "tariffs",
            "version": 1,
            "effective_date": "2026-01-01",
            "audience": "public",
            "tenant_id": None,
            "source_path": "a.md",
        }
        return parse_document(DocMeta.model_validate(fields | meta), self.folder)


def texts(document: ParsedDocument, strategy: Strategy, settings: ChunkSettings) -> list[str]:
    return [chunk.text for chunk in chunk_document(document, strategy, settings)]


def limits(max_tokens: int, overlap_tokens: int = 0) -> ChunkSettings:
    return ChunkSettings(max_tokens=max_tokens, overlap_tokens=overlap_tokens)


def assert_covers(source: str, chunks: Sequence[Chunk], *, overlapping: bool) -> None:
    """Every chunk is a piece of the source, after removing a repeated table header, and only
    whitespace of the source is in no chunk."""
    search_from = end = 0
    for chunk in chunks:
        body = chunk.text
        start = source.find(body, search_from)
        if start < 0:
            body = body.split("\n", 2)[2]
            start = source.find(body, search_from)
        assert start >= 0, f"not in the source: {chunk.text}"
        assert not source[end:start].strip(), f"lost: {source[end:start]}"
        end = start + len(body)
        search_from = start + 1 if overlapping else end
    assert not source[end:].strip(), f"lost: {source[end:]}"


# --- all strategies ---


@every_strategy
@every_size
def test_no_chunk_is_over_the_limit(
    documents: tuple[ParsedDocument, ...], strategy: Strategy, settings: ChunkSettings
) -> None:
    for doc in documents:
        for chunk in chunk_document(doc, strategy, settings):
            assert 0 < chunk.token_count <= settings.max_tokens, doc.meta.source_path
            assert chunk.token_count == estimate_tokens(chunk.text)


@every_strategy
@every_size
def test_tables_are_cut_between_rows_and_every_part_has_the_header(
    documents: tuple[ParsedDocument, ...], strategy: Strategy, settings: ChunkSettings
) -> None:
    for doc in documents:
        source_lines = doc.text.splitlines()
        for chunk in chunk_document(doc, strategy, settings):
            for table in re.findall(r"(?:^\|.*\n?)+", chunk.text, flags=re.MULTILINE):
                rows = table.splitlines()
                assert set(rows) <= set(source_lines), doc.meta.source_path
                assert len(rows) >= 3, "a header without rows"
                assert set(rows[1]) == set("| -"), "no header row"


@every_strategy
@every_size
def test_same_input_gives_the_same_chunks_numbered_from_zero(
    documents: tuple[ParsedDocument, ...], strategy: Strategy, settings: ChunkSettings
) -> None:
    for doc in documents:
        chunks = chunk_document(doc, strategy, settings)
        assert chunks == chunk_document(doc, strategy, settings)
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


@every_strategy
def test_document_and_acl_fields_are_copied(
    documents: tuple[ParsedDocument, ...], strategy: Strategy
) -> None:
    assert any(doc.meta.tenant_id for doc in documents)
    for doc in documents:
        for chunk in chunk_document(doc, strategy, SMALL):
            for field in ("doc_id", "version", "language", "audience", "tenant_id"):
                assert getattr(chunk, field) == getattr(doc.meta, field)
            assert chunk.strategy == strategy


@every_strategy
def test_split_table_repeats_its_header(make: Maker, strategy: Strategy) -> None:
    rows = [f"| row {i} | {i * 100} |" for i in range(30)]
    doc = make("\n".join(["# Max", "", "| Name | Price |", "| --- | --- |", *rows]))
    chunks = texts(doc, strategy, limits(40))
    assert len(chunks) > 2
    for text in chunks:
        assert text.count("| Name | Price |\n| --- | --- |\n| row") == 1
    assert [line for text in chunks for line in text.splitlines() if "| row" in line] == rows


@every_strategy
def test_table_row_over_the_limit_is_an_error_that_names_the_document(
    make: Maker, strategy: Strategy
) -> None:
    doc = make(f"# Max\n\n| a |\n| --- |\n| {'word ' * 100} |")
    with pytest.raises(ChunkError, match=r"a\.md"):
        chunk_document(doc, strategy, limits(50))


# --- fixed ---


@every_size
def test_fixed_loses_no_text(
    documents: tuple[ParsedDocument, ...], settings: ChunkSettings
) -> None:
    for doc in documents:
        assert_covers(doc.text, chunk_document(doc, "fixed", settings), overlapping=True)


def test_fixed_chunks_overlap(make: Maker) -> None:
    words = [f"w{i:03}" for i in range(200)]
    chunks = [text.split() for text in texts(make(" ".join(words)), "fixed", limits(50, 10))]
    assert len(chunks) > 2
    for before, after in pairwise(chunks):
        shared = [word for word in after if word in before]
        assert shared == before[-len(shared) :]
        assert 8 <= estimate_tokens(" ".join(shared)) <= 10
        assert len(after) > len(shared)


def test_fixed_overlap_inside_a_table_is_whole_rows_under_a_header(make: Maker) -> None:
    rows = [f"| row {i} | {i * 100} |" for i in range(12)]
    doc = make("\n".join(["| Name | Price |", "| --- | --- |", *rows]))
    # A row is 4 or 5 tokens, so 10 tokens of overlap are two rows.
    chunks = texts(doc, "fixed", limits(40, 10))
    assert len(chunks) > 1
    for before, after in pairwise(chunks):
        lines = after.splitlines()
        assert lines[:2] == ["| Name | Price |", "| --- | --- |"]
        assert lines[2:4] == before.splitlines()[-2:]


def test_fixed_ignores_headings(make: Maker) -> None:
    doc = make("# Max\n\nA.\n\n## Price\n\nB.")
    assert texts(doc, "fixed", DEFAULT) == [doc.text]


# --- recursive ---


@every_size
def test_recursive_loses_no_text(
    documents: tuple[ParsedDocument, ...], settings: ChunkSettings
) -> None:
    for doc in documents:
        assert_covers(doc.text, chunk_document(doc, "recursive", settings), overlapping=False)


def test_recursive_makes_one_chunk_per_section_that_fits(
    documents: tuple[ParsedDocument, ...],
) -> None:
    for doc in documents:
        assert len(chunk_document(doc, "recursive", DEFAULT)) == len(doc.sections)


def test_recursive_starts_a_section_with_its_new_headings(make: Maker) -> None:
    doc = make("# Max\n\n## Price\n\n### Month\n\nA.\n\n### Year\n\nB.\n\n## Empty")
    assert texts(doc, "recursive", DEFAULT) == [
        "# Max\n\n## Price\n\n### Month\n\nA.",
        "### Year\n\nB.",
        "## Empty",
    ]


def test_long_section_is_split_between_paragraphs(make: Maker) -> None:
    first, second = "Прва реченица. Втора реченица.", "Трета реченица. Четврта реченица."
    doc = make(f"{first}\n\n{second}")
    assert texts(doc, "recursive", limits(30)) == [f"# Max\n\n{first}", second]


@pytest.mark.parametrize(
    ("sentences", "separator"),
    [
        (["Цената е 649 ден. месечно за сите.", "Потоа важи нова цена."], " "),
        (["Повикот е 12 ден./мин во зоната.", "SMS пораката е 4 ден. по порака."], " "),
        (["1. Исклучете го рутерот веднаш.", "2. Почекајте една минута."], "\n"),
        (["- Прва ставка од оваа листа", "- втора ставка од оваа листа"], "\n"),
    ],
)
def test_long_paragraph_is_split_between_sentences(
    make: Maker, sentences: list[str], separator: str
) -> None:
    # Room for one sentence and a few words more, so a cut anywhere else would show.
    limit = max(map(estimate_tokens, sentences)) + estimate_tokens("# Max\n\n") + 3
    doc = make(separator.join(sentences))
    assert texts(doc, "recursive", limits(limit)) == [f"# Max\n\n{sentences[0]}", sentences[1]]


def test_number_of_a_list_item_stays_with_its_text(make: Maker) -> None:
    doc = make("Прво направете го ова.\n1. Исклучете го рутерот веднаш.")
    assert texts(doc, "recursive", limits(20))[1] == "1. Исклучете го рутерот веднаш."


def test_long_sentence_is_split_between_words(make: Maker) -> None:
    words = [f"w{i:03}" for i in range(60)]
    chunks = texts(make(" ".join(words)), "recursive", limits(30))
    assert len(chunks) > 1
    assert " ".join(chunks).removeprefix("# Max\n\n").split() == words


# --- contextual ---


@every_size
def test_contextual_is_recursive_with_the_path_instead_of_the_headings(
    documents: tuple[ParsedDocument, ...], settings: ChunkSettings
) -> None:
    for doc in documents:
        prefixes = {f"{' › '.join(section.heading_path)}:" for section in doc.sections}
        recursive = texts(doc, "recursive", settings)
        contextual = texts(doc, "contextual", settings)
        assert len(recursive) == len(contextual)
        for plain, with_context in zip(recursive, contextual, strict=True):
            prefix, body = with_context.split("\n", 1)
            assert prefix in prefixes
            assert re.sub(r"\A(#+ .*\n+)+", "", plain) == body


def test_every_part_of_a_section_has_the_prefix(make: Maker) -> None:
    doc = make(f"# Max\n\n## Роаминг\n\n{'Текст за роаминг. ' * 20}")
    chunks = texts(doc, "contextual", limits(60))
    assert len(chunks) > 2
    assert all(text.startswith("Max › Роаминг:\nТекст") for text in chunks)


@pytest.mark.parametrize("strategy", ["recursive", "contextual"])
@pytest.mark.parametrize("body", ["Текст.", ""])
def test_path_that_leaves_no_room_is_an_error(make: Maker, strategy: Strategy, body: str) -> None:
    doc = make(f"# Max\n\n## {'Роаминг ' * 20}\n\n{body}")
    with pytest.raises(ChunkError, match=r"a\.md"):
        chunk_document(doc, strategy, limits(30))


# --- settings and make chunk ---


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "200")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "0")
    assert ChunkSettings() == limits(200, 0)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValidationError):
        limits(size, overlap)


def test_output_has_the_statistics_and_one_document_cut_three_ways(
    documents: tuple[ParsedDocument, ...], tmp_path: Path
) -> None:
    write_output(documents, DEFAULT, tmp_path)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    sections = sum(len(doc.sections) for doc in documents)
    assert f"| recursive | {sections} |" in summary
    example = (tmp_path / "example.md").read_text(encoding="utf-8")
    for strategy in STRATEGIES:
        assert f"## {strategy}" in example
    assert "Роаминг: зони и цени › Напомени:" in example
