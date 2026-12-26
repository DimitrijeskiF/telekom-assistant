"""Alembic runs this file for every command: connect to Postgres and run the migrations."""

from logging.config import fileConfig

from alembic import context
from alembic.util import CommandError
from sqlalchemy import create_engine, pool
from telekom_ingestion.config import DatabaseSettings, database_url

# In public, not in kb: the downgrade of the first migration drops kb, and Alembic still has to
# update this table afterwards. The name leaves room for other packages with their own migrations.
VERSION_TABLE = "kb_alembic_version"
VERSION_TABLE_SCHEMA = "public"


def run_migrations() -> None:
    engine = create_engine(database_url(DatabaseSettings()), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            version_table=VERSION_TABLE,
            version_table_schema=VERSION_TABLE_SCHEMA,
        )
        # Postgres DDL is transactional: if a migration fails, nothing of the run remains.
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise CommandError("offline mode (--sql) is not supported; run against a database")

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name, disable_existing_loggers=False)

run_migrations()
