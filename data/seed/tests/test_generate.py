"""Invariants of the generated dataset. Pure Python, no database."""

import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

import pytest
from telekom_seed.generate import (
    AS_OF,
    CUSTOMER_COUNT,
    OVERDUE_CUSTOMERS,
    PERIODS,
    ROAMING_SPIKE_CUSTOMERS,
    SEED,
    Dataset,
    Invoice,
    fingerprint,
    generate,
)


@pytest.fixture(scope="module")
def data() -> Dataset:
    return generate()


def test_counts(data: Dataset) -> None:
    public_plans = [p for p in data.plans if p.tenant_id is None]
    custom_plans = [p for p in data.plans if p.tenant_id is not None]
    assert len(public_plans) == 6
    assert "Max" in {p.name for p in public_plans}
    assert len(custom_plans) == 3
    assert len(data.customers) == CUSTOMER_COUNT == 1000
    assert len(data.subscriptions) == 1000
    assert len(data.invoices) == len(data.usage) == 1000 * 12


def test_one_invoice_and_one_usage_row_per_customer_and_month(data: Dataset) -> None:
    expected = sorted((c.id, period) for c in data.customers for period in PERIODS)
    assert sorted((i.customer_id, i.period) for i in data.invoices) == expected
    assert sorted((u.customer_id, u.month) for u in data.usage) == expected


def test_one_active_subscription_per_customer(data: Dataset) -> None:
    active = [s.customer_id for s in data.subscriptions if s.end_date is None]
    assert sorted(active) == [c.id for c in data.customers]
    assert all(s.start_date < PERIODS[0] for s in data.subscriptions)


def test_invoice_total_equals_sum_of_line_items(data: Dataset) -> None:
    wrong = [i.id for i in data.invoices if i.total != sum(li.amount for li in i.line_items)]
    assert wrong == []


def test_every_row_references_existing_rows(data: Dataset) -> None:
    customer_ids = {c.id for c in data.customers}
    plan_ids = {p.id for p in data.plans}
    assert [i.id for i in data.invoices if i.customer_id not in customer_ids] == []
    assert [u for u in data.usage if u.customer_id not in customer_ids] == []
    assert [s.id for s in data.subscriptions if s.customer_id not in customer_ids] == []
    assert [s.id for s in data.subscriptions if s.plan_id not in plan_ids] == []


def test_roaming_line_matches_usage(data: Dataset) -> None:
    roaming = {(u.customer_id, u.month): u.roaming_charges for u in data.usage}
    for invoice in data.invoices:
        billed = sum(li.amount for li in invoice.line_items if li.code == "roaming")
        assert billed == roaming[invoice.customer_id, invoice.period], invoice.id


def test_status_is_consistent_with_due_date(data: Dataset) -> None:
    assert {i.status for i in data.invoices} == {"paid", "unpaid", "overdue"}
    assert [i.id for i in data.invoices if i.status == "overdue" and i.due_date >= AS_OF] == []
    assert [i.id for i in data.invoices if i.status == "unpaid" and i.due_date < AS_OF] == []


def test_roaming_spike_anomaly(data: Dataset) -> None:
    by_customer: dict[int, list[Invoice]] = defaultdict(list)
    for invoice in data.invoices:
        by_customer[invoice.customer_id].append(invoice)

    spiked = []
    for customer_id, invoices in by_customer.items():
        median = statistics.median(i.total for i in invoices)
        jumps = [i for i in invoices if i.total >= 3 * median]
        if jumps:
            # The jump must come from roaming, not from the plan fee.
            assert all([li.code for li in i.line_items] == ["plan_fee", "roaming"] for i in jumps)
            spiked.append(customer_id)
    assert len(spiked) == ROAMING_SPIKE_CUSTOMERS


def test_overdue_anomaly(data: Dataset) -> None:
    overdue_customers = {i.customer_id for i in data.invoices if i.status == "overdue"}
    assert len(overdue_customers) == OVERDUE_CUSTOMERS


def test_b2b_custom_plans_belong_to_the_subscriber_tenant(data: Dataset) -> None:
    customer = {c.id: c for c in data.customers}
    plan = {p.id: p for p in data.plans}
    on_custom = [
        (customer[s.customer_id], plan[s.plan_id])
        for s in data.subscriptions
        if plan[s.plan_id].tenant_id is not None
    ]
    # Every custom plan has subscribers, all B2B lines of the tenant that owns the plan.
    assert {p.id for _, p in on_custom} == {p.id for p in data.plans if p.tenant_id}
    assert [(c.id, p.id) for c, p in on_custom if c.tenant_id != p.tenant_id] == []
    assert {c.segment for c, _ in on_custom} == {"B2B"}


def test_contacts_are_unique_and_fake(data: Dataset) -> None:
    phones = [c.phone for c in data.customers]
    emails = [c.email for c in data.customers]
    assert len(set(phones)) == len(phones)
    assert len(set(emails)) == len(emails)
    assert all(re.fullmatch(r"\+38970000\d{3}", phone) for phone in phones)
    for c in data.customers:
        _, domain = c.email.split("@")
        assert c.email.isascii(), c.email
        if c.segment == "B2C":
            assert domain == "example.com", c.email
        else:
            assert domain == f"{c.tenant_id.removeprefix('b2b-')}.example", c.email


def test_tenants(data: Dataset) -> None:
    assert {c.tenant_id for c in data.customers if c.segment == "B2C"} == {"b2c"}
    lines = Counter(c.tenant_id for c in data.customers if c.segment == "B2B")
    assert all(tenant.startswith("b2b-") for tenant in lines)
    assert min(lines.values()) >= 2


def test_generation_is_deterministic_across_processes(data: Dataset) -> None:
    # Different hash seeds change set and str-hash ordering between processes; the
    # fingerprint must not depend on them.
    code = "from telekom_seed.generate import fingerprint, generate; print(fingerprint(generate()))"
    for hash_seed in ("1", "2"):
        result = subprocess.run(  # noqa: S603 - fixed argv, runs this interpreter only
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == fingerprint(data)


def test_seed_changes_the_data(data: Dataset) -> None:
    assert fingerprint(generate(SEED + 1)) != fingerprint(data)
