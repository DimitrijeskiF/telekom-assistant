"""Load the document templates in content/*.yaml and fill in their numbers.

A template never contains an amount. It names one, for example {plans[Max].monthly_price}, and the
value comes from the billing data or, for what billing does not have, from content/facts.yaml.
An unknown name stops the build.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from telekom_seed.generate import Dataset, Plan

from telekom_docs.model import Audience, DocMeta, Language

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
FACTS_FILE = "facts.yaml"

# billing.plans.roaming_included in words.
ROAMING_LABELS: dict[str, dict[bool, str]] = {
    "mk": {True: "Вклучен", False: "Не е вклучен"},
    "en": {True: "Included", False: "Not included"},
    "sq": {True: "I përfshirë", False: "Nuk përfshihet"},
}

PositiveInt = Annotated[int, Field(gt=0)]


class ContentError(ValueError):
    """A content file is invalid, or a template uses a name that does not exist."""


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ZoneRates(_Strict):
    """Whole MKD, VAT included: per minute, per minute, per message, per MB."""

    call_out: PositiveInt
    call_in: PositiveInt
    sms: PositiveInt
    data_mb: PositiveInt


class StoreHours(_Strict):
    weekdays: str
    saturday: str
    sunday: str | None = None  # None: closed


class Facts(_Strict):
    """Every number in the documents that billing does not have."""

    roaming: dict[Literal["region", "eu", "world"], ZoneRates]
    previous_prices: dict[str, PositiveInt]  # public plan name -> monthly price before the current
    notice_days: PositiveInt
    store_hours: dict[str, StoreHours]


class DocSource(_Strict):
    """One document in a content file. The category is the name of the file."""

    doc_id: str
    title: str
    language: Language
    version: int = 1
    effective_date: date
    format: Literal["md", "html", "pdf"] = "md"
    audience: Audience = "public"
    tenant_id: str | None = None  # a company contract; {plan} is then that company's custom plan
    plan: str | None = None  # a public plan; fills {plan} and {price}
    previous_price: bool = False  # {price} is the one before the current
    summary: str = ""  # fills {summary}, for bodies shared through a YAML alias
    near_duplicate_of: str | None = None  # planted on purpose; not written to the manifest
    body: str


@dataclass(frozen=True)
class Doc:
    meta: DocMeta
    body: str  # Markdown without the title
    near_duplicate_of: str | None = None


def load_facts(content_dir: Path = CONTENT_DIR) -> Facts:
    return Facts.model_validate(_read_yaml(content_dir / FACTS_FILE))


def load_docs(content_dir: Path, data: Dataset) -> tuple[Doc, ...]:
    """All documents, in file name order and then in the order of each file."""
    facts = load_facts(content_dir)
    docs = []
    for path in sorted(content_dir.glob("*.yaml")):
        if path.name == FACTS_FILE:
            continue
        for raw in _read_yaml(path)["docs"]:
            try:
                docs.append(_build(DocSource.model_validate(raw), path.stem, facts, data))
            except (ValueError, LookupError, AttributeError) as exc:
                message = f"{path.name}: {raw.get('doc_id')}: {type(exc).__name__}: {exc}"
                raise ContentError(message) from exc
    return tuple(docs)


def _build(source: DocSource, category: str, facts: Facts, data: Dataset) -> Doc:
    values = _values(source, facts, data)
    meta = DocMeta.model_validate(
        {
            "doc_id": source.doc_id,
            "title": source.title.format_map(values),
            "language": source.language,
            "category": category,
            "version": source.version,
            "effective_date": source.effective_date,
            "audience": source.audience,
            "tenant_id": source.tenant_id,
            "source_path": f"{category}/{source.doc_id}-v{source.version}.{source.format}",
        }
    )
    return Doc(meta, source.body.format_map(values).strip(), source.near_duplicate_of)


def _values(source: DocSource, facts: Facts, data: Dataset) -> dict[str, Any]:
    """What the placeholders of this document can name. Custom plans are left out of `plans`, so
    only the contract of the owning tenant can state a negotiated price."""
    public = {plan.name: plan for plan in data.plans if plan.tenant_id is None}
    labels = ROAMING_LABELS[source.language]
    (due_day,) = {invoice.due_date.day for invoice in data.invoices}
    values: dict[str, Any] = {
        "plans": public,
        "roaming": facts.roaming,
        "roaming_label": {name: labels[plan.roaming_included] for name, plan in public.items()},
        "due_day": due_day,
        "notice_days": facts.notice_days,
        "hours": facts.store_hours,
        "effective": f"{source.effective_date:%d.%m.%Y}",
    }

    plan: Plan | None = None
    if source.tenant_id is not None:
        (plan,) = [plan for plan in data.plans if plan.tenant_id == source.tenant_id]
        values["company"] = plan.name.removeprefix("Custom: ")
        values["lines"] = Counter(c.tenant_id for c in data.customers)[source.tenant_id]
    elif source.plan is not None:
        plan = public[source.plan]
    if plan is not None:
        values["plan"] = plan
        values["plan_roaming"] = labels[plan.roaming_included]
        values["price"] = (
            facts.previous_prices[plan.name] if source.previous_price else plan.monthly_price
        )
    values["summary"] = source.summary.format_map(values)
    return values


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))
