"""Load a Dataset into Postgres: drop and recreate the billing schema in one transaction."""

import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from telekom_seed.generate import Dataset

# data/seed/schema.sql. Resolves from the source tree; workspace members are installed editable.
SCHEMA_SQL = Path(__file__).resolve().parents[2] / "schema.sql"

REQUIRED_ENV = ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB")


class ConfigError(RuntimeError):
    """Required connection settings are missing from the environment."""


def connect_from_env(env: Mapping[str, str] = os.environ) -> psycopg.Connection:
    missing = [name for name in REQUIRED_ENV if not env.get(name)]
    if missing:
        raise ConfigError(f"{', '.join(missing)} not set; copy .env.example to .env")
    # autocommit: load() opens its own explicit transaction block.
    return psycopg.connect(
        host=env.get("POSTGRES_HOST", "127.0.0.1"),
        port=env.get("POSTGRES_PORT", "5432"),
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        dbname=env["POSTGRES_DB"],
        autocommit=True,
    )


def load(conn: psycopg.Connection, data: Dataset) -> None:
    """Replace the billing schema with `data`. Postgres DDL is transactional, so on any error
    the previous schema and data stay as they were."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS billing CASCADE")
        # bytes, not str: the file is trusted DDL, and psycopg accepts bytes as a query.
        # Without parameters, several statements may run in one execute().
        cur.execute(SCHEMA_SQL.read_bytes())

        # COPY is Postgres's bulk-load path. Order follows the foreign keys.
        with cur.copy(
            "COPY billing.plans"
            " (id, name, monthly_price, data_gb, minutes, roaming_included, tenant_id)"
            " FROM STDIN"
        ) as copy:
            for p in data.plans:
                copy.write_row(
                    (
                        p.id,
                        p.name,
                        p.monthly_price,
                        p.data_gb,
                        p.minutes,
                        p.roaming_included,
                        p.tenant_id,
                    )
                )
        with cur.copy(
            "COPY billing.customers"
            " (id, full_name, email, phone, city, segment, tenant_id, preferred_language)"
            " FROM STDIN"
        ) as copy:
            for c in data.customers:
                copy.write_row(
                    (
                        c.id,
                        c.full_name,
                        c.email,
                        c.phone,
                        c.city,
                        c.segment,
                        c.tenant_id,
                        c.preferred_language,
                    )
                )
        with cur.copy(
            "COPY billing.subscriptions (id, customer_id, plan_id, start_date, end_date) FROM STDIN"
        ) as copy:
            for s in data.subscriptions:
                copy.write_row((s.id, s.customer_id, s.plan_id, s.start_date, s.end_date))
        with cur.copy(
            "COPY billing.invoices"
            " (id, customer_id, period, due_date, total, status, line_items)"
            " FROM STDIN"
        ) as copy:
            for i in data.invoices:
                line_items = Jsonb([asdict(item) for item in i.line_items])
                copy.write_row(
                    (i.id, i.customer_id, i.period, i.due_date, i.total, i.status, line_items)
                )
        with cur.copy(
            "COPY billing.usage (customer_id, month, data_gb, minutes, roaming_charges) FROM STDIN"
        ) as copy:
            for u in data.usage:
                copy.write_row((u.customer_id, u.month, u.data_gb, u.minutes, u.roaming_charges))
