"""Deterministic generator for the synthetic TelekomMK billing data.

`generate()` is pure: no I/O, no wall clock, no global random state. The same seed gives the
same Dataset on every run and in every process (see the cross-process test).
"""

import hashlib
import random
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from telekom_seed import reference_data as ref

SEED = 389  # North Macedonia's calling code; any fixed int works
CUSTOMER_COUNT = 1000
B2B_COUNT = sum(lines for _, _, lines in ref.COMPANIES)  # 120
ALBANIAN_NAME_SHARE = 0.3

# Fixed calendar, never derived from today, so the data does not change as time passes.
PERIODS = (date(2025, 12, 1), *(date(2026, month, 1) for month in range(1, 12)))
AS_OF = date(2026, 12, 10)  # invoice statuses are as seen on this day
SUBSCRIPTIONS_START = date(2019, 1, 1)  # every subscription starts before the first period

# Anomalies. The two customer groups do not overlap.
ROAMING_SPIKE_CUSTOMERS = 30
ROAMING_SPIKE_MONTHS = (date(2026, 6, 1), date(2026, 7, 1), date(2026, 8, 1), date(2026, 9, 1))
OVERDUE_CUSTOMERS = 40

LATEST_PAID_SHARE = 0.6  # share of not-yet-due invoices already paid on AS_OF

# Fake phone block +389 70 000 xxx: room for exactly 1,000 numbers.
PHONE_PREFIX = "+38970000"

Segment = Literal["B2C", "B2B"]
Status = Literal["paid", "unpaid", "overdue"]


@dataclass(frozen=True)
class Plan:
    id: int
    name: str
    monthly_price: int
    data_gb: int
    minutes: int
    roaming_included: bool
    tenant_id: str | None


@dataclass(frozen=True)
class Customer:
    id: int
    full_name: str
    email: str
    phone: str
    city: str
    segment: Segment
    tenant_id: str
    preferred_language: str


@dataclass(frozen=True)
class Subscription:
    id: int
    customer_id: int
    plan_id: int
    start_date: date
    end_date: date | None


@dataclass(frozen=True)
class LineItem:
    code: Literal["plan_fee", "roaming"]
    description: str
    amount: int


@dataclass(frozen=True)
class Invoice:
    id: int
    customer_id: int
    period: date
    due_date: date
    total: int
    status: Status
    line_items: tuple[LineItem, ...]


@dataclass(frozen=True)
class Usage:
    customer_id: int
    month: date
    data_gb: Decimal
    minutes: int
    roaming_charges: int


@dataclass(frozen=True)
class Dataset:
    plans: tuple[Plan, ...]
    customers: tuple[Customer, ...]
    subscriptions: tuple[Subscription, ...]
    invoices: tuple[Invoice, ...]
    usage: tuple[Usage, ...]


def generate(seed: int = SEED) -> Dataset:
    # Seeded PRNG for reproducible fake data; nothing here is security-sensitive.
    rng = random.Random(seed)  # noqa: S311
    plans = _plans()
    customers = _customers(rng)
    subscriptions = _subscriptions(rng, customers, plans)
    plan_by_id = {plan.id: plan for plan in plans}
    plan_by_customer = {sub.customer_id: plan_by_id[sub.plan_id] for sub in subscriptions}
    usage, invoices = _usage_and_invoices(rng, customers, plan_by_customer)
    return Dataset(
        plans=tuple(plans),
        customers=tuple(customers),
        subscriptions=tuple(subscriptions),
        invoices=tuple(invoices),
        usage=tuple(usage),
    )


def fingerprint(data: Dataset) -> str:
    """Hash of the whole dataset, to compare runs."""
    return hashlib.sha256(repr(data).encode()).hexdigest()


def _plans() -> list[Plan]:
    plans = [
        Plan(id_, name, price, data_gb, minutes, roaming, tenant_id=None)
        for id_, (name, price, data_gb, minutes, roaming) in enumerate(ref.PUBLIC_PLANS, start=1)
    ]
    company_names = {slug: name for slug, name, _ in ref.COMPANIES}
    for slug, (price, data_gb, minutes) in ref.CUSTOM_PLANS.items():
        name = f"Custom: {company_names[slug]}"
        plans.append(Plan(len(plans) + 1, name, price, data_gb, minutes, True, f"b2b-{slug}"))
    return plans


def _customers(rng: random.Random) -> list[Customer]:
    # Which ids are B2B lines, and which company each line belongs to.
    b2b_ids = sorted(rng.sample(range(1, CUSTOMER_COUNT + 1), B2B_COUNT))
    company_slots = [slug for slug, _, lines in ref.COMPANIES for _ in range(lines)]
    rng.shuffle(company_slots)
    company_by_id = dict(zip(b2b_ids, company_slots, strict=True))
    phone_suffixes = rng.sample(range(1000), CUSTOMER_COUNT)

    customers = []
    for customer_id in range(1, CUSTOMER_COUNT + 1):
        if rng.random() < ALBANIAN_NAME_SHARE:
            female = rng.random() < 0.5
            first_names = ref.AL_FEMALE_FIRST_NAMES if female else ref.AL_MALE_FIRST_NAMES
            first, last = rng.choice(first_names), rng.choice(ref.AL_SURNAMES)
            city = _weighted(rng, ref.AL_CITIES)
            language = _weighted(rng, ref.AL_LANGUAGES)
        else:
            female = rng.random() < 0.5
            first_names = ref.MK_FEMALE_FIRST_NAMES if female else ref.MK_MALE_FIRST_NAMES
            surname = rng.choice(ref.MK_SURNAMES)
            first, last = rng.choice(first_names), _feminine(surname) if female else surname
            city = _weighted(rng, ref.MK_CITIES)
            language = _weighted(rng, ref.MK_LANGUAGES)

        company = company_by_id.get(customer_id)
        domain = f"{company}.example" if company else "example.com"
        customers.append(
            Customer(
                id=customer_id,
                full_name=f"{first} {last}",
                email=f"{_ascii(first)}.{_ascii(last)}.{customer_id:04d}@{domain}",
                phone=f"{PHONE_PREFIX}{phone_suffixes[customer_id - 1]:03d}",
                city=city,
                segment="B2B" if company else "B2C",
                tenant_id=f"b2b-{company}" if company else "b2c",
                preferred_language=language,
            )
        )
    return customers


def _subscriptions(
    rng: random.Random, customers: Sequence[Customer], plans: Sequence[Plan]
) -> list[Subscription]:
    plan_by_name = {plan.name: plan for plan in plans}
    custom_plan_by_tenant = {plan.tenant_id: plan for plan in plans if plan.tenant_id}
    start_window_days = (PERIODS[0] - SUBSCRIPTIONS_START).days

    subscriptions = []
    for customer in customers:
        if customer.tenant_id in custom_plan_by_tenant:
            plan = custom_plan_by_tenant[customer.tenant_id]
        elif customer.segment == "B2B":
            plan = plan_by_name[_weighted(rng, ref.B2B_PLAN_WEIGHTS)]
        else:
            plan = plan_by_name[_weighted(rng, ref.B2C_PLAN_WEIGHTS)]
        start = SUBSCRIPTIONS_START + timedelta(days=rng.randrange(start_window_days))
        subscriptions.append(Subscription(customer.id, customer.id, plan.id, start, None))
    return subscriptions


def _usage_and_invoices(
    rng: random.Random, customers: Sequence[Customer], plan_by_customer: dict[int, Plan]
) -> tuple[list[Usage], list[Invoice]]:
    # Anomalies first, picked from lists in id order (never from sets).
    spike_candidates = [c.id for c in customers if not plan_by_customer[c.id].roaming_included]
    spike_ids = rng.sample(spike_candidates, ROAMING_SPIKE_CUSTOMERS)
    spike_month = {cid: rng.choice(ROAMING_SPIKE_MONTHS) for cid in spike_ids}
    overdue_candidates = [c.id for c in customers if c.id not in spike_month]
    overdue_ids = rng.sample(overdue_candidates, OVERDUE_CUSTOMERS)
    # Each overdue customer has not paid the 1-3 periods before the latest one, nor the latest.
    unpaid_periods = {cid: PERIODS[-1 - rng.randint(1, 3) :] for cid in overdue_ids}

    usage: list[Usage] = []
    invoices: list[Invoice] = []
    for customer in customers:
        plan = plan_by_customer[customer.id]
        for period in PERIODS:
            if spike_month.get(customer.id) == period:
                roaming = rng.randint(4500, 14000)
            else:
                roaming = _minor_roaming(rng, plan, period)
            # 15-100% of the allowance, in hundredths of a GB. Speed is throttled after the
            # allowance, so there are no overage charges.
            data_hundredths = rng.randint(15 * plan.data_gb, 100 * plan.data_gb)
            usage.append(
                Usage(
                    customer_id=customer.id,
                    month=period,
                    data_gb=Decimal(data_hundredths).scaleb(-2),
                    minutes=min(plan.minutes, rng.randint(30, 900)),
                    roaming_charges=roaming,
                )
            )

            line_items = [LineItem("plan_fee", f"Monthly fee: {plan.name}", plan.monthly_price)]
            if roaming:
                line_items.append(LineItem("roaming", "Roaming charges", roaming))
            due_date = _next_month(period).replace(day=15)
            invoices.append(
                Invoice(
                    id=len(invoices) + 1,
                    customer_id=customer.id,
                    period=period,
                    due_date=due_date,
                    total=sum(item.amount for item in line_items),
                    status=_status(rng, due_date, period in unpaid_periods.get(customer.id, ())),
                    line_items=tuple(line_items),
                )
            )
    return usage, invoices


def _minor_roaming(rng: random.Random, plan: Plan, period: date) -> int:
    """Occasional small roaming charges (more in summer); none on plans that include roaming."""
    if plan.roaming_included:
        return 0
    chance = 0.08 if period.month in (7, 8) else 0.03
    return rng.randint(90, 650) if rng.random() < chance else 0


def _status(rng: random.Random, due_date: date, not_paid: bool) -> Status:
    if due_date >= AS_OF:  # not due yet
        return "unpaid" if not_paid or rng.random() >= LATEST_PAID_SHARE else "paid"
    return "overdue" if not_paid else "paid"


def _next_month(day: date) -> date:
    return date(day.year + day.month // 12, day.month % 12 + 1, 1)


def _weighted[T](rng: random.Random, options: Sequence[tuple[T, int]]) -> T:
    values = [value for value, _ in options]
    weights = [weight for _, weight in options]
    return rng.choices(values, weights=weights)[0]


def _feminine(surname: str) -> str:
    """Feminine form of a Macedonian surname: Petrovski -> Petrovska, Nikolov -> Nikolova."""
    if surname.endswith("ski"):
        return surname[:-1] + "a"
    return surname + "a"


def _ascii(name: str) -> str:
    """ASCII-only lowercase form for email addresses: 'Gëzim' -> 'gezim', 'Štip' -> 'stip'."""
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
