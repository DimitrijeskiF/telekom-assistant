"""The committed knowledge base in data/docs: complete, valid, and in line with the billing data.

These tests read the published files, PDFs included, and not the templates, so they check what the
ingestion pipeline will see."""

import difflib
import html
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from pypdf import PdfReader
from telekom_docs.__main__ import DOCS_DIR
from telekom_docs.build import MANIFEST_FILE, write_docs
from telekom_docs.content import CONTENT_DIR, Doc, Facts, load_docs, load_facts
from telekom_docs.model import DocMeta, load_manifest
from telekom_seed.generate import AS_OF, PERIODS, Dataset, Plan, generate
from telekom_seed.load import connect_from_env, load

AMOUNT = re.compile(r"(\d[\d.,]*)\s*(?:ден\.|денари|MKD|denarë)")
PRICE = re.compile(r"(?:Месечна цена|Monthly price)\D*(\d+) (?:ден\.|MKD)")
DATA_GB = re.compile(r"(?:Мобилен интернет|Mobile data)\D*(\d+) GB")
MINUTES = re.compile(r"(?:Минути|Minutes)\D*(\d+)")


@dataclass(frozen=True)
class Published:
    meta: DocMeta
    text: str  # without markup, whitespace collapsed


def read_text(path: Path) -> str:
    if path.suffix == ".pdf":
        text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    else:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".html":
            text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return " ".join(text.split())


def amounts(text: str) -> set[int]:
    """Every MKD amount. int() fails on separators on purpose: the documents use plain digits."""
    return {int(amount.rstrip(".,")) for amount in AMOUNT.findall(text)}


@pytest.fixture(scope="module")
def data() -> Dataset:
    return generate()


@pytest.fixture(scope="module")
def facts() -> Facts:
    return load_facts()


@pytest.fixture(scope="module")
def sources(data: Dataset) -> tuple[Doc, ...]:
    return load_docs(CONTENT_DIR, data)


@pytest.fixture(scope="module")
def published() -> tuple[Published, ...]:
    metas = load_manifest(DOCS_DIR / MANIFEST_FILE)
    return tuple(Published(meta, read_text(DOCS_DIR / meta.source_path)) for meta in metas)


def current_terms(published: tuple[Published, ...], plan: Plan) -> tuple[int, int, int]:
    """(price, GB, minutes) as stated in the current sheet or contract of `plan`."""
    doc_id = (
        f"contract-{plan.tenant_id.removeprefix('b2b-')}"
        if plan.tenant_id
        else f"tariff-{plan.name.lower().replace(' ', '-')}"
    )
    versions = [doc for doc in published if doc.meta.doc_id == doc_id]
    text = max(versions, key=lambda doc: doc.meta.effective_date).text
    found = [pattern.search(text) for pattern in (PRICE, DATA_GB, MINUTES)]
    price, data_gb, minutes = (int(match[1]) if match else -1 for match in found)
    return price, data_gb, minutes


def test_manifest_and_folder_list_the_same_files() -> None:
    listed = {meta.source_path for meta in load_manifest(DOCS_DIR / MANIFEST_FILE)}
    on_disk = {p.relative_to(DOCS_DIR).as_posix() for p in DOCS_DIR.rglob("*") if p.is_file()}
    assert on_disk - {".DS_Store"} == listed | {MANIFEST_FILE}


def test_corpus_composition(published: tuple[Published, ...]) -> None:
    metas = [doc.meta for doc in published]
    assert len(metas) == 80
    assert Counter(meta.language for meta in metas) == {"mk": 56, "en": 20, "sq": 4}
    assert sum(meta.source_path.endswith(".pdf") for meta in metas) == 5
    assert sum(meta.audience == "b2b" for meta in metas) == 5
    assert {meta.category for meta in metas if meta.audience == "b2b"} == {"b2b"}


def test_every_plan_has_a_current_sheet_with_the_billing_terms(
    published: tuple[Published, ...], data: Dataset
) -> None:
    assert len(data.plans) == 9
    stated = {plan.name: current_terms(published, plan) for plan in data.plans}
    assert stated == {p.name: (p.monthly_price, p.data_gb, p.minutes) for p in data.plans}


def test_plans_named_as_including_roaming_match_billing(
    published: tuple[Published, ...], data: Dataset
) -> None:
    # Several documents name these plans in a sentence, which no placeholder keeps up to date.
    public = {plan.name: plan.roaming_included for plan in data.plans if plan.tenant_id is None}
    included = [name for name, has_roaming in public.items() if has_roaming]
    excluded = [name for name, has_roaming in public.items() if not has_roaming]
    (zones,) = [doc.text for doc in published if doc.meta.doc_id == "roaming-zones-en"]
    assert f"included in the {' and '.join(included)} plans" in zones
    assert f"without roaming: {', '.join(excluded[:-1])} and {excluded[-1]}." in zones


def test_current_prices_apply_from_the_first_billed_month(
    published: tuple[Published, ...], data: Dataset
) -> None:
    # Every seeded invoice charges the current price, so an older version must end before them.
    dates = defaultdict(list)
    for meta in sorted((doc.meta for doc in published), key=lambda meta: meta.version):
        if meta.doc_id.startswith("tariff-"):
            dates[meta.doc_id].append(meta.effective_date)
    assert len(dates) == 6
    for doc_id, (*older, current) in dates.items():
        assert current == PERIODS[0], doc_id
        assert all(day < PERIODS[0] for day in older), doc_id


def test_no_document_is_from_the_future(published: tuple[Published, ...]) -> None:
    assert [doc.meta.doc_id for doc in published if doc.meta.effective_date > AS_OF] == []


def test_every_amount_is_a_billing_price_or_a_listed_fact(
    published: tuple[Published, ...], data: Dataset, facts: Facts
) -> None:
    known = {plan.monthly_price for plan in data.plans} | set(facts.previous_prices.values())
    for rates in facts.roaming.values():
        known |= set(rates.model_dump().values())
    unknown = {doc.meta.source_path: amounts(doc.text) - known for doc in published}
    assert {path: found for path, found in unknown.items() if found} == {}


def test_no_other_currency(published: tuple[Published, ...]) -> None:
    pattern = re.compile(r"€|\bEUR\b|\beuros?\b|\bевра\b|\$", re.IGNORECASE)
    assert [doc.meta.source_path for doc in published if pattern.search(doc.text)] == []


def test_no_word_mixes_cyrillic_and_latin_letters(published: tuple[Published, ...]) -> None:
    # A Cyrillic letter in "Max" looks the same on screen, but search would not find the word.
    mixed = re.compile(r"[^\W\d_]*(?:[a-zA-Z][Ѐ-ӿ]|[Ѐ-ӿ][a-zA-Z])[^\W\d_]*")
    found = {doc.meta.source_path: mixed.findall(doc.text) for doc in published}
    assert {path: words for path, words in found.items() if words} == {}


def test_previous_prices_appear_only_where_planted(
    published: tuple[Published, ...], facts: Facts
) -> None:
    old = set(facts.previous_prices.values())
    with_old_price = {
        (doc.meta.doc_id, doc.meta.version) for doc in published if amounts(doc.text) & old
    }
    assert with_old_price == {("tariff-smart", 1), ("tariff-plus", 1), ("smart-plan-offer-en", 1)}


def test_outdated_page_contradicts_the_current_price(
    published: tuple[Published, ...], data: Dataset, facts: Facts
) -> None:
    (page,) = [doc for doc in published if doc.meta.doc_id == "smart-plan-offer-en"]
    (smart,) = [plan for plan in data.plans if plan.name == "Smart"]
    assert amounts(page.text) == {facts.previous_prices["Smart"]}
    assert smart.monthly_price not in amounts(page.text)


def test_negotiated_terms_stay_in_the_contract_of_their_tenant(
    published: tuple[Published, ...], data: Dataset
) -> None:
    custom = [plan for plan in data.plans if plan.tenant_id]
    assert {doc.meta.tenant_id for doc in published} == {None, *(p.tenant_id for p in custom)}
    for plan in custom:
        company = plan.name.removeprefix("Custom: ")
        leaks = [
            doc.meta.source_path
            for doc in published
            if doc.meta.tenant_id != plan.tenant_id
            and (company in doc.text or plan.monthly_price in amounts(doc.text))
        ]
        assert leaks == [], company


def test_near_duplicates_are_similar_but_not_identical(sources: tuple[Doc, ...]) -> None:
    by_id = {doc.meta.doc_id: doc for doc in sources}
    planted = [doc for doc in sources if doc.near_duplicate_of]
    assert len(planted) == 3
    for doc in planted:
        assert doc.near_duplicate_of is not None
        original = by_id[doc.near_duplicate_of]
        ratio = difflib.SequenceMatcher(None, original.body.split(), doc.body.split()).ratio()
        assert 0.7 <= ratio < 1, (doc.meta.doc_id, ratio)
        assert doc.meta.language == original.meta.language


def test_committed_files_match_the_generator(sources: tuple[Doc, ...], tmp_path: Path) -> None:
    # Fails when a template or a billing price changed without `make docs`.
    write_docs(sources, tmp_path)
    for fresh in sorted(p for p in tmp_path.rglob("*") if p.is_file()):
        committed = DOCS_DIR / fresh.relative_to(tmp_path)
        if fresh.suffix == ".pdf":  # by text: compressed bytes may differ between platforms
            assert read_text(committed) == read_text(fresh), committed
        else:
            assert committed.read_bytes() == fresh.read_bytes(), committed


def test_generation_is_deterministic_across_processes(tmp_path: Path) -> None:
    code = (
        "import sys; from pathlib import Path; from telekom_docs.build import write_docs; "
        "from telekom_docs.content import CONTENT_DIR, load_docs; "
        "from telekom_seed.generate import generate; "
        "write_docs(load_docs(CONTENT_DIR, generate()), Path(sys.argv[1]))"
    )
    runs = []
    for hash_seed in ("1", "2"):
        out_dir = tmp_path / hash_seed
        out_dir.mkdir()
        subprocess.run(  # noqa: S603 - fixed argv, runs this interpreter only
            [sys.executable, "-c", code, str(out_dir)],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            check=True,
        )
        files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        runs.append({p.relative_to(out_dir): p.read_bytes() for p in files})
    assert runs[0] == runs[1]


@pytest.fixture(scope="module")
def conn() -> Iterator[psycopg.Connection]:
    with connect_from_env() as connection:
        yield connection


@pytest.mark.integration
def test_sheets_match_the_plans_table(
    conn: psycopg.Connection, published: tuple[Published, ...], data: Dataset
) -> None:
    load(conn, data)
    rows = conn.execute("SELECT name, monthly_price, data_gb, minutes FROM billing.plans")
    expected = {name: (price, data_gb, minutes) for name, price, data_gb, minutes in rows}
    assert {plan.name: current_terms(published, plan) for plan in data.plans} == expected
