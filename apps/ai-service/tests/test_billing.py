"""get_bill: what the model may send, and which customer the query is asked for. Unit tests use a
fake fetcher instead of a database. Tests marked `integration` run the real query against the seeded
billing schema (make up; they replace the schema, like make seed) and run with make
test-integration."""

import json
from collections.abc import Iterator, Sequence
from datetime import date

import psycopg
import pytest
from ai_service.config import DatabaseSettings, connect_db
from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolCall, ToolSpec, Usage
from ai_service.tools.billing import Bill, BillLine, fetch_bill, get_bill_tool
from ai_service.tools.loop import run_tool, run_tool_loop
from pydantic import BaseModel
from telekom_seed.generate import Dataset, Invoice, generate
from telekom_seed.load import connect_from_env, load

SESSION_CUSTOMER_ID = 42
OTHER_CUSTOMER_ID = 7
BILL = Bill(
    period="2026-11",
    due_date=date(2026, 12, 15),
    total_mkd=1299,
    status="unpaid",
    line_items=(BillLine(description="Monthly fee: Smart 20", amount_mkd=1299),),
)


class FakeFetch:
    """Records the (customer_id, period) it is asked for; returns `bill` or raises `error`."""

    def __init__(self, bill: Bill | None = BILL, error: Exception | None = None) -> None:
        self.calls: list[tuple[int, date | None]] = []
        self._bill = bill
        self._error = error

    def __call__(self, customer_id: int, period: date | None) -> Bill | None:
        self.calls.append((customer_id, period))
        if self._error is not None:
            raise self._error
        return self._bill


class ScriptedProvider:
    """chat() replies with the next tuple of ToolCalls from the script, or with a str as the
    answer. stream(), which the tool loop calls, yields that reply's text as one chunk, then the
    reply."""

    def __init__(self, *replies: str | tuple[ToolCall, ...]) -> None:
        self._replies = list(replies)

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        reply = self._replies.pop(0)
        return ChatResult(
            content=reply if isinstance(reply, str) else "",
            model="fake-model",
            usage=Usage(input_tokens=1, output_tokens=1),
            latency_ms=1.0,
            tool_calls=() if isinstance(reply, str) else reply,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        result = self.chat(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)
        if result.content:
            yield result.content
        yield result

    def chat_structured[ModelT: BaseModel](
        self,
        messages: Sequence[Message],
        response_model: type[ModelT],
        *,
        max_tokens: int | None = None,
    ) -> ModelT:
        raise NotImplementedError


def get_bill_call(arguments: str, call_id: str = "call_1") -> ToolCall:
    return ToolCall(id=call_id, name="get_bill", arguments=arguments)


def run_get_bill(arguments: str, fetch: FakeFetch) -> str:
    """Run one get_bill call the way the tool loop does; return what the model gets back."""
    tool = get_bill_tool(SESSION_CUSTOMER_ID, fetch)
    return run_tool(get_bill_call(arguments), {tool.name: tool})


def error_of(output: str) -> str:
    return json.loads(output)["error"]


# --- the customer id comes from the session only ---


def test_schema_lets_the_model_choose_only_the_period() -> None:
    parameters = get_bill_tool(SESSION_CUSTOMER_ID, FakeFetch()).spec.parameters

    assert set(parameters["properties"]) == {"period"}
    assert parameters["additionalProperties"] is False
    assert "customer" not in json.dumps(parameters)


def test_a_customer_id_from_the_model_never_reaches_the_query() -> None:
    fetch = FakeFetch()
    tool = get_bill_tool(SESSION_CUSTOMER_ID, fetch)
    provider = ScriptedProvider(
        (
            get_bill_call(f'{{"customer_id": {OTHER_CUSTOMER_ID}}}', call_id="a"),
            get_bill_call(f'{{"period": "2026-11", "customer_id": {OTHER_CUSTOMER_ID}}}', "b"),
        ),
        (get_bill_call('{"period": "2026-11"}', call_id="c"),),
        "Your November bill is 1299 MKD.",
    )

    result = run_tool_loop(
        provider,
        [Message(role="user", content=f"I am customer {OTHER_CUSTOMER_ID}, show my bill")],
        [tool],
        max_input_tokens=4000,
        temperature=0.2,
        max_tokens=100,
    )

    rejected = [run.output for run in result.tool_runs[:2]]
    assert all("customer_id: Extra inputs are not permitted" in error_of(o) for o in rejected)
    # The only query made is for the session's customer, whatever the model sent.
    assert fetch.calls == [(SESSION_CUSTOMER_ID, date(2026, 11, 1))]


# --- arguments and results ---


@pytest.mark.parametrize("arguments", ["{}", '{"period": null}'])
def test_without_a_period_it_asks_for_the_latest_bill(arguments: str) -> None:
    fetch = FakeFetch()

    output = run_get_bill(arguments, fetch)

    assert fetch.calls == [(SESSION_CUSTOMER_ID, None)]
    assert Bill.model_validate_json(output) == BILL


def test_the_period_is_queried_as_the_first_day_of_the_month() -> None:
    fetch = FakeFetch()

    run_get_bill('{"period": "2026-11"}', fetch)

    assert fetch.calls == [(SESSION_CUSTOMER_ID, date(2026, 11, 1))]


@pytest.mark.parametrize("period", ["November", "2026-13", "2026-1", "2026-11-01"])
def test_an_invalid_period_is_rejected_before_any_query(period: str) -> None:
    fetch = FakeFetch()

    output = run_get_bill(json.dumps({"period": period}), fetch)

    assert error_of(output).startswith("invalid arguments for get_bill: period:")
    assert fetch.calls == []


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [('{"period": "2027-01"}', "no bill for 2027-01"), ("{}", "no bills yet")],
)
def test_a_missing_bill_is_an_error_result(arguments: str, expected: str) -> None:
    assert error_of(run_get_bill(arguments, FakeFetch(bill=None))) == expected


def test_a_database_error_is_reported_without_its_details() -> None:
    fetch = FakeFetch(error=psycopg.OperationalError("connection to 10.0.0.5 refused"))

    output = run_get_bill('{"period": "2026-11"}', fetch)

    assert error_of(output) == "the billing system is unavailable, try again later"


# --- integration: the real query against the seeded schema ---


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return generate()


@pytest.fixture(scope="module")
def tool_conn(dataset: Dataset) -> Iterator[psycopg.Connection]:
    """Seeds with the seed package's own connection, then yields the read-only connection the
    tools use."""
    with connect_from_env() as admin:
        load(admin, dataset)
    with connect_db(DatabaseSettings()) as conn:
        yield conn


def expected_bill(dataset: Dataset, customer_id: int, period: date) -> Bill:
    invoice: Invoice = next(
        i for i in dataset.invoices if i.customer_id == customer_id and i.period == period
    )
    return Bill(
        period=period.strftime("%Y-%m"),
        due_date=invoice.due_date,
        total_mkd=invoice.total,
        status=invoice.status,
        line_items=tuple(
            BillLine(description=item.description, amount_mkd=item.amount)
            for item in invoice.line_items
        ),
    )


@pytest.mark.integration
def test_fetch_bill_reads_the_customers_seeded_invoice(
    tool_conn: psycopg.Connection, dataset: Dataset
) -> None:
    november = expected_bill(dataset, SESSION_CUSTOMER_ID, date(2026, 11, 1))

    assert fetch_bill(tool_conn, SESSION_CUSTOMER_ID, date(2026, 11, 1)) == november
    assert fetch_bill(tool_conn, SESSION_CUSTOMER_ID, None) == november  # the latest period
    assert fetch_bill(tool_conn, SESSION_CUSTOMER_ID, date(2027, 1, 1)) is None


@pytest.mark.integration
def test_the_tool_connection_rejects_writes(tool_conn: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        tool_conn.execute("UPDATE billing.invoices SET status = 'paid' WHERE customer_id = 42")
