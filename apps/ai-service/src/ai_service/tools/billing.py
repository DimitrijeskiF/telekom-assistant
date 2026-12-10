"""get_bill: the logged-in customer's bill for one month, read from billing.invoices.

The customer is fixed when the tool is built, from the session. It is not a parameter: the model
can choose only the month, so no hallucination and no instruction injected into the conversation
can make the tool read another customer's bill."""

import logging
from collections.abc import Callable
from datetime import date
from typing import Literal

import psycopg
from pydantic import BaseModel, ConfigDict, Field

from ai_service.router.schema import Period
from ai_service.tools.loop import Tool, ToolError

logger = logging.getLogger(__name__)

GET_BILL_DESCRIPTION = (
    "Get the logged-in customer's TelekomMK bill for one month: total in MKD, due date, payment "
    "status and line items. Without a period it returns the latest bill."
)

_BILL_QUERY = """
SELECT period, due_date, total, status, line_items
FROM billing.invoices
WHERE customer_id = %(customer_id)s
  AND (%(period)s::date IS NULL OR period = %(period)s::date)
ORDER BY period DESC
LIMIT 1
"""


class GetBillArgs(BaseModel):
    # The arguments the model may choose. extra="forbid" rejects any other key, a customer_id
    # included, and also puts additionalProperties: false into the schema the model is shown.
    # No docstring on purpose: pydantic copies it into the schema's description, and the model
    # reads tool schemas, so it would become prompt text. The field description below is meant to.

    model_config = ConfigDict(frozen=True, extra="forbid")

    period: Period | None = Field(
        default=None,
        description="Billing month as YYYY-MM, for example 2026-11. Omit for the latest bill.",
    )


class BillLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    amount_mkd: int


class Bill(BaseModel):
    """What the model gets back. The _mkd suffixes state the currency, so the model does not have
    to guess it."""

    model_config = ConfigDict(frozen=True)

    period: str  # YYYY-MM
    due_date: date
    total_mkd: int
    status: Literal["paid", "unpaid", "overdue"]
    line_items: tuple[BillLine, ...]


# (customer_id, first day of the month or None for the latest) -> the bill, or None if there is none
BillFetcher = Callable[[int, date | None], Bill | None]


def fetch_bill(conn: psycopg.Connection, customer_id: int, period: date | None) -> Bill | None:
    """One parameterized SELECT: the customer's invoice for `period`, or the latest one."""
    row = conn.execute(_BILL_QUERY, {"customer_id": customer_id, "period": period}).fetchone()
    if row is None:
        return None
    period_start, due_date, total, status, line_items = row
    return Bill(
        period=period_start.strftime("%Y-%m"),
        due_date=due_date,
        total_mkd=total,
        status=status,
        line_items=tuple(
            BillLine(description=item["description"], amount_mkd=item["amount"])
            for item in line_items
        ),
    )


def get_bill_tool(customer_id: int, fetch: BillFetcher) -> Tool[GetBillArgs]:
    """get_bill for the session's `customer_id`. `fetch` does the reading (in the app:
    functools.partial(fetch_bill, conn)); tests pass a fake to see which customer it gets."""

    def handler(args: GetBillArgs) -> str:
        period = _first_day(args.period) if args.period else None
        try:
            bill = fetch(customer_id, period)
        except psycopg.Error as exc:
            logger.exception("get_bill failed for customer %d", customer_id)
            raise ToolError("the billing system is unavailable, try again later") from exc
        if bill is None:
            raise ToolError(f"no bill for {args.period}" if args.period else "no bills yet")
        return bill.model_dump_json()

    return Tool(
        name="get_bill",
        description=GET_BILL_DESCRIPTION,
        args_model=GetBillArgs,
        handler=handler,
    )


def _first_day(period: str) -> date:
    """Turn "2026-11" into 2026-11-01, the date billing.invoices.period stores."""
    year, month = period.split("-")
    return date(int(year), int(month), 1)
