"""Filling the content templates: where each number in a document comes from."""

from pathlib import Path

import pytest
import yaml
from telekom_docs.content import ContentError, Doc, load_docs
from telekom_seed.generate import Dataset, generate

FACTS = {
    "roaming": {
        "region": {"call_out": 12, "call_in": 4, "sms": 4, "data_mb": 2},
        "eu": {"call_out": 18, "call_in": 6, "sms": 6, "data_mb": 3},
        "world": {"call_out": 90, "call_in": 45, "sms": 25, "data_mb": 45},
    },
    "previous_prices": {"Smart": 649},
    "notice_days": 30,
    "store_hours": {"street": {"weekdays": "08:30-19:00", "saturday": "09:00-15:00"}},
}
SOURCE = {
    "doc_id": "example",
    "title": "Example",
    "language": "en",
    "effective_date": "2025-12-01",
    "body": "Text.",
}


@pytest.fixture(scope="module")
def data() -> Dataset:
    return generate()


def load_one(tmp_path: Path, data: Dataset, **fields: object) -> Doc:
    """Load a content folder that holds one document, SOURCE with `fields` on top."""
    (tmp_path / "facts.yaml").write_text(yaml.safe_dump(FACTS), encoding="utf-8")
    (tmp_path / "faq.yaml").write_text(
        yaml.safe_dump({"docs": [SOURCE | fields]}), encoding="utf-8"
    )
    (doc,) = load_docs(tmp_path, data)
    return doc


def test_metadata_defaults_and_path(tmp_path: Path, data: Dataset) -> None:
    meta = load_one(tmp_path, data).meta
    assert (meta.category, meta.version, meta.audience) == ("faq", 1, "public")
    assert meta.tenant_id is None
    assert meta.source_path == "faq/example-v1.md"


def test_plan_prices_come_from_billing(tmp_path: Path, data: Dataset) -> None:
    doc = load_one(tmp_path, data, body="Max: {plans[Max].monthly_price} MKD")
    (expected,) = [plan.monthly_price for plan in data.plans if plan.name == "Max"]
    assert doc.body == f"Max: {expected} MKD"


def test_plan_sheet_uses_the_current_price(tmp_path: Path, data: Dataset) -> None:
    doc = load_one(tmp_path, data, plan="Smart", title="{plan.name}", body="{price} MKD")
    assert (doc.meta.title, doc.body) == ("Smart", "699 MKD")


def test_summary_is_filled_before_it_goes_into_the_body(tmp_path: Path, data: Dataset) -> None:
    doc = load_one(tmp_path, data, plan="Smart", summary="{plan.name} is small.", body="{summary}")
    assert doc.body == "Smart is small."


def test_previous_price_comes_from_the_facts(tmp_path: Path, data: Dataset) -> None:
    doc = load_one(tmp_path, data, plan="Smart", previous_price=True, body="{price} MKD")
    assert doc.body == "649 MKD"


def test_contract_uses_the_plan_of_its_tenant(tmp_path: Path, data: Dataset) -> None:
    doc = load_one(
        tmp_path,
        data,
        audience="b2b",
        tenant_id="b2b-vardar-logistika",
        body="{company}: {lines} lines, {price} MKD",
    )
    assert doc.meta.tenant_id == "b2b-vardar-logistika"
    assert doc.body == "Vardar Logistika: 25 lines, 1050 MKD"


def test_custom_plan_is_not_available_to_other_documents(tmp_path: Path, data: Dataset) -> None:
    # Only the tenant's own contract may state a negotiated price.
    with pytest.raises(ContentError, match="example"):
        load_one(tmp_path, data, plan="Custom: Vardar Logistika", body="{price}")


def test_roaming_rates_and_rules(tmp_path: Path, data: Dataset) -> None:
    doc = load_one(
        tmp_path,
        data,
        body="{roaming[eu].data_mb} {roaming_label[Max]} {roaming_label[Start]} {due_day} "
        "{notice_days} {hours[street].saturday} {effective}",
    )
    assert doc.body == "3 Included Not included 15 30 09:00-15:00 01.12.2025"


@pytest.mark.parametrize(
    "body",
    ["{plans[Super 50].monthly_price}", "{plans[Max].yearly_price}", "{price}", "{"],
)
def test_bad_placeholder_fails_and_names_the_document(
    tmp_path: Path, data: Dataset, body: str
) -> None:
    with pytest.raises(ContentError, match="example"):
        load_one(tmp_path, data, body=body)


def test_unknown_field_is_rejected(tmp_path: Path, data: Dataset) -> None:
    with pytest.raises(ContentError, match="efective_date"):
        load_one(tmp_path, data, efective_date="2025-12-01")
