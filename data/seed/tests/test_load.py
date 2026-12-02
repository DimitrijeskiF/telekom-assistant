"""Loading into Postgres. Tests marked `integration` need `make up` and run with
`make test-integration`; they replace the billing schema, the same as `make seed`."""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from telekom_seed.generate import generate
from telekom_seed.load import ConfigError, connect_from_env, load

# table -> primary key columns, for a stable row order
TABLES = {
    "plans": ("id",),
    "customers": ("id",),
    "subscriptions": ("id",),
    "invoices": ("id",),
    "usage": ("customer_id", "month"),
}


def test_connect_from_env_names_the_missing_variables() -> None:
    with pytest.raises(ConfigError, match="POSTGRES_PASSWORD, POSTGRES_DB not set"):
        connect_from_env({"POSTGRES_USER": "telekom"})


@pytest.fixture(scope="module")
def conn() -> Iterator[psycopg.Connection]:
    with connect_from_env() as connection:
        yield connection


@pytest.fixture(scope="module")
def seeded(conn: psycopg.Connection) -> psycopg.Connection:
    load(conn, generate())
    return conn


def snapshot(conn: psycopg.Connection) -> dict[str, tuple[int, str]]:
    """Row count and md5 over all rows of every billing table."""
    result = {}
    for table, key in TABLES.items():
        query = sql.SQL(
            "SELECT count(*), md5(string_agg(t::text, '|' ORDER BY {key})) FROM {table} AS t"
        ).format(
            key=sql.SQL(", ").join(map(sql.Identifier, key)),
            table=sql.Identifier("billing", table),
        )
        row = conn.execute(query).fetchone()
        assert row is not None
        result[table] = (row[0], row[1])
    return result


@pytest.mark.integration
def test_seeding_twice_gives_identical_tables(conn: psycopg.Connection) -> None:
    load(conn, generate())
    first = snapshot(conn)
    load(conn, generate())
    assert snapshot(conn) == first
    assert {table: count for table, (count, _) in first.items()} == {
        "plans": 9,
        "customers": 1000,
        "subscriptions": 1000,
        "invoices": 12000,
        "usage": 12000,
    }


@pytest.mark.integration
def test_invoice_total_equals_sum_of_line_items_in_db(seeded: psycopg.Connection) -> None:
    row = seeded.execute(
        """
        SELECT count(*) FROM billing.invoices AS i
        WHERE i.total <> (
            SELECT coalesce(sum((li ->> 'amount')::integer), 0)
            FROM jsonb_array_elements(i.line_items) AS li
        )
        """
    ).fetchone()
    assert row == (0,)


@pytest.mark.integration
def test_every_invoice_has_a_customer_in_db(seeded: psycopg.Connection) -> None:
    row = seeded.execute(
        """
        SELECT count(*) FROM billing.invoices AS i
        LEFT JOIN billing.customers AS c ON c.id = i.customer_id
        WHERE c.id IS NULL
        """
    ).fetchone()
    assert row == (0,)


@pytest.mark.integration
def test_tables_live_in_the_billing_schema(seeded: psycopg.Connection) -> None:
    rows = seeded.execute(
        """
        SELECT table_schema, table_name FROM information_schema.tables
        WHERE table_name = ANY(%s) AND table_schema NOT IN ('pg_catalog', 'information_schema')
        """,
        (list(TABLES),),
    ).fetchall()
    assert sorted(rows) == sorted(("billing", table) for table in TABLES)
