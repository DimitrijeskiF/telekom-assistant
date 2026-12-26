"""The kb migrations against a real Postgres. Needs `make up`; runs with `make test-integration`.

A downgrade deletes the whole knowledge base, so everything here runs in a scratch database on the
same server, never in POSTGRES_DB itself."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import errors, sql
from telekom_ingestion.config import DatabaseSettings

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"
SCRATCH_DB = "telekom_kb_test"
INDEXES = {
    "chunks_embedding_hnsw": "USING hnsw (embedding vector_cosine_ops)",
    "chunks_text_search_gin": "USING gin (text_search)",
    "chunks_filter": "USING btree (strategy, language, audience, tenant_id)",
}


def connect(dbname: str) -> psycopg.Connection:
    settings = DatabaseSettings()
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password.get_secret_value(),
        dbname=dbname,
        autocommit=True,
    )


@pytest.fixture
def alembic_config(monkeypatch: pytest.MonkeyPatch) -> Iterator[Config]:
    """Alembic pointed at an empty scratch database, which is dropped afterwards."""
    drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(SCRATCH_DB))
    with connect(DatabaseSettings().db) as admin:
        admin.execute(drop)  # left over if an earlier run was killed
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(SCRATCH_DB)))
        try:
            monkeypatch.setenv("POSTGRES_DB", SCRATCH_DB)
            yield Config(ALEMBIC_INI)
        finally:
            admin.execute(drop)


@pytest.fixture
def conn(alembic_config: Config) -> Iterator[psycopg.Connection]:
    """A connection to the scratch database, migrated to head."""
    command.upgrade(alembic_config, "head")
    with connect(SCRATCH_DB) as connection:
        yield connection


def schema_snapshot() -> list[tuple[Any, ...]]:
    """Every column, constraint and index in schema kb; empty if the schema does not exist."""
    with connect(SCRATCH_DB) as connection:
        return connection.execute(
            """
            SELECT 'column', table_name::text, column_name::text,
                   concat_ws(' ', udt_name, is_nullable, column_default, generation_expression)
            FROM information_schema.columns WHERE table_schema = 'kb'
            UNION ALL
            SELECT 'constraint', c.conrelid::regclass::text, c.conname::text,
                   pg_get_constraintdef(c.oid)
            FROM pg_constraint AS c JOIN pg_namespace AS n ON n.oid = c.connamespace
            WHERE n.nspname = 'kb'
            UNION ALL
            SELECT 'index', tablename::text, indexname::text, indexdef
            FROM pg_indexes WHERE schemaname = 'kb'
            ORDER BY 1, 2, 3
            """
        ).fetchall()


def insert(conn: psycopg.Connection, table: str, row: dict[str, Any]) -> int:
    query = sql.SQL("INSERT INTO {} ({}) VALUES ({}) RETURNING id").format(
        sql.Identifier("kb", table),
        sql.SQL(", ").join(map(sql.Identifier, row)),
        sql.SQL(", ").join(map(sql.Placeholder, row)),
    )
    result = conn.execute(query, row).fetchone()
    assert result is not None
    return result[0]


def add_document(conn: psycopg.Connection, **overrides: object) -> int:
    row = {
        "doc_id": "contract-acme",
        "version": 1,
        "title": "Договорени услови",
        "language": "mk",
        "category": "b2b",
        "effective_date": "2026-01-01",
        "audience": "b2b",
        "tenant_id": "b2b-acme",
        "source_path": "b2b/contract-acme-v1.md",
        "content_hash": "0" * 64,
    }
    return insert(conn, "documents", row | overrides)


def add_chunk(conn: psycopg.Connection, document_id: int, **overrides: object) -> int:
    row = {
        "document_id": document_id,
        "strategy": "fixed",
        "chunk_index": 0,
        "text": "Роаминг во Албанија",
        "token_count": 5,
        "embedding": str([0.1] * 1024),
        "embedding_model": "bge-m3",
        "language": "mk",
        "audience": "b2b",
        "tenant_id": "b2b-acme",
    }
    return insert(conn, "chunks", row | overrides)


def count_chunks(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT count(*) FROM kb.chunks").fetchone()
    assert row is not None
    return row[0]


def test_upgrade_downgrade_upgrade(alembic_config: Config) -> None:
    command.upgrade(alembic_config, "head")
    first = schema_snapshot()
    assert {table for kind, table, *_ in first if kind == "column"} == {"documents", "chunks"}
    indexes = {name: definition for kind, _, name, definition in first if kind == "index"}
    for name, expected in INDEXES.items():
        assert expected in indexes[name]

    command.downgrade(alembic_config, "base")
    assert schema_snapshot() == []
    with connect(SCRATCH_DB) as connection:
        assert connection.execute("SELECT to_regnamespace('kb')").fetchone() == (None,)

    command.upgrade(alembic_config, "head")
    assert schema_snapshot() == first


def test_chunk_with_the_acl_of_its_document_is_accepted(conn: psycopg.Connection) -> None:
    add_chunk(conn, add_document(conn))
    public = add_document(
        conn, doc_id="faq-roaming", category="faq", audience="public", tenant_id=None
    )
    add_chunk(conn, public, audience="public", tenant_id=None)
    assert count_chunks(conn) == 2


@pytest.mark.parametrize(
    "wrong",
    [
        {"tenant_id": None},  # would show one company's contract to every B2B customer
        {"tenant_id": "b2b-other"},
        {"audience": "public"},
        {"language": "en"},
    ],
)
def test_chunk_with_another_acl_than_its_document_is_rejected(
    conn: psycopg.Connection, wrong: dict[str, object]
) -> None:
    document_id = add_document(conn)
    with pytest.raises(errors.ForeignKeyViolation):
        add_chunk(conn, document_id, **wrong)


def test_acl_of_a_document_with_chunks_cannot_change(conn: psycopg.Connection) -> None:
    add_chunk(conn, add_document(conn))
    with pytest.raises(errors.ForeignKeyViolation):
        conn.execute("UPDATE kb.documents SET tenant_id = 'b2b-other'")


def test_tenant_document_must_be_b2b(conn: psycopg.Connection) -> None:
    with pytest.raises(errors.CheckViolation):
        add_document(conn, audience="public")


def test_document_versions_are_unique(conn: psycopg.Connection) -> None:
    add_document(conn)
    add_document(conn, version=2)
    with pytest.raises(errors.UniqueViolation):
        add_document(conn)


def test_chunk_index_is_unique_per_document_and_strategy(conn: psycopg.Connection) -> None:
    document_id = add_document(conn)
    add_chunk(conn, document_id)
    add_chunk(conn, document_id, strategy="recursive")
    with pytest.raises(errors.UniqueViolation):
        add_chunk(conn, document_id)


def test_embedding_of_another_dimension_is_rejected(conn: psycopg.Connection) -> None:
    document_id = add_document(conn)
    with pytest.raises(errors.DataException, match="expected 1024 dimensions, not 768"):
        add_chunk(conn, document_id, embedding=str([0.1] * 768))


def test_text_search_ignores_case_in_macedonian(conn: psycopg.Connection) -> None:
    add_chunk(conn, add_document(conn))
    row = conn.execute(
        "SELECT count(*) FROM kb.chunks WHERE text_search @@ plainto_tsquery('simple', 'РОАМИНГ')"
    ).fetchone()
    assert row == (1,)


def test_deleting_a_document_deletes_its_chunks(conn: psycopg.Connection) -> None:
    add_chunk(conn, add_document(conn))
    conn.execute("DELETE FROM kb.documents")
    assert count_chunks(conn) == 0


def content_hash_comment() -> str | None:
    with connect(SCRATCH_DB) as connection:
        row = connection.execute(
            """
            SELECT col_description(attrelid, attnum) FROM pg_attribute
            WHERE attrelid = 'kb.documents'::regclass AND attname = 'content_hash'
            """
        ).fetchone()
    assert row is not None
    return row[0]


def test_0002_updates_the_content_hash_comment(alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0002")
    assert content_hash_comment() == "SHA-256 of the normalized text, in hex"
    command.downgrade(alembic_config, "0001")
    assert content_hash_comment() == "SHA-256 of the source file, in hex"
