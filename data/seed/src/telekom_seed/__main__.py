"""`python -m telekom_seed` (make seed): replace the billing schema with freshly generated data."""

import sys

import psycopg

from telekom_seed.generate import fingerprint, generate
from telekom_seed.load import ConfigError, connect_from_env, load


def main() -> int:
    data = generate()
    try:
        with connect_from_env() as conn:
            load(conn, data)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        hint = "check that `make up` is running and the POSTGRES_* values in .env"
        print(f"error: cannot connect to Postgres ({hint})\n{exc}", file=sys.stderr)
        return 1

    print(
        f"seeded schema billing: {len(data.plans)} plans, {len(data.customers)} customers, "
        f"{len(data.subscriptions)} subscriptions, {len(data.invoices)} invoices, "
        f"{len(data.usage)} usage rows"
    )
    print(f"dataset fingerprint: {fingerprint(data)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
