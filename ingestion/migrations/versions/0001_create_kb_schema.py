"""Create the kb schema: documents and chunks."""

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None

# The CHECK lists of language, category and audience match telekom_docs.model.DocMeta, which
# validates data/docs/manifest.yaml.
CREATE_DOCUMENTS = """
CREATE TABLE kb.documents (
    id             bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    doc_id         text        NOT NULL,
    version        integer     NOT NULL CHECK (version >= 1),
    title          text        NOT NULL,
    language       text        NOT NULL CHECK (language IN ('mk', 'en', 'sq')),
    category       text        NOT NULL CHECK (
        category IN ('tariffs', 'roaming', 'faq', 'troubleshooting', 'stores', 'b2b')
    ),
    effective_date date        NOT NULL,
    audience       text        NOT NULL CHECK (audience IN ('public', 'b2b')),
    tenant_id      text        CHECK (tenant_id <> ''),
    tenant_key     text        NOT NULL GENERATED ALWAYS AS (coalesce(tenant_id, '')) STORED,
    source_path    text        NOT NULL,
    content_hash   text        NOT NULL,
    ingested_at    timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT documents_doc_id_version_key UNIQUE (doc_id, version),
    -- Target of the foreign key in kb.chunks, which needs a constraint on exactly these columns
    CONSTRAINT documents_acl_key UNIQUE (id, language, audience, tenant_key),
    CONSTRAINT documents_tenant_is_b2b CHECK (tenant_id IS NULL OR audience = 'b2b')
)
"""

# language, audience and tenant_id are copies, so that a search filters without a join. The foreign
# key covers them, so a copy cannot differ from its document. It uses tenant_key because Postgres
# does not check a foreign key when one of its columns is NULL: a chunk of one company's contract
# stored with tenant_id NULL would otherwise pass, and every B2B customer could read it.
CREATE_CHUNKS = """
CREATE TABLE kb.chunks (
    id              bigint       GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id     bigint       NOT NULL,
    strategy        text         NOT NULL CHECK (strategy IN ('fixed', 'recursive', 'contextual')),
    chunk_index     integer      NOT NULL CHECK (chunk_index >= 0),
    text            text         NOT NULL,
    token_count     integer      NOT NULL CHECK (token_count > 0),
    embedding       vector(1024) NOT NULL,
    embedding_model text         NOT NULL,
    text_search     tsvector     NOT NULL GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
    language        text         NOT NULL,
    audience        text         NOT NULL,
    tenant_id       text         CHECK (tenant_id <> ''),
    tenant_key      text         NOT NULL GENERATED ALWAYS AS (coalesce(tenant_id, '')) STORED,
    CONSTRAINT chunks_document_strategy_index_key UNIQUE (document_id, strategy, chunk_index),
    CONSTRAINT chunks_document_acl_fkey
        FOREIGN KEY (document_id, language, audience, tenant_key)
        REFERENCES kb.documents (id, language, audience, tenant_key) ON DELETE CASCADE
)
"""

COMMENTS = (
    "COMMENT ON TABLE kb.documents IS 'One row per document version'",
    "COMMENT ON COLUMN kb.documents.tenant_id IS "
    "'Set: only this business customer may see it. NULL: everyone in audience may'",
    "COMMENT ON COLUMN kb.documents.tenant_key IS "
    "'tenant_id with NULL as empty string, for the foreign key of kb.chunks'",
    "COMMENT ON COLUMN kb.documents.content_hash IS 'SHA-256 of the source file, in hex'",
    "COMMENT ON COLUMN kb.chunks.chunk_index IS "
    "'Position in the document, from 0, per chunking strategy'",
    "COMMENT ON COLUMN kb.chunks.embedding_model IS "
    "'Vectors of different models are not comparable: a search must use one model'",
    "COMMENT ON COLUMN kb.chunks.text_search IS "
    "'Config simple (lowercase, no stemming): Postgres has no Macedonian dictionary'",
    "COMMENT ON COLUMN kb.chunks.tenant_id IS "
    "'Copy from the document, like language and audience; enforced by chunks_document_acl_fkey'",
)

INDEXES = (
    # Only the cosine distance operator (<=>) uses this index.
    "CREATE INDEX chunks_embedding_hnsw ON kb.chunks USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX chunks_text_search_gin ON kb.chunks USING gin (text_search)",
    "CREATE INDEX chunks_filter ON kb.chunks (strategy, language, audience, tenant_id)",
)


def upgrade() -> None:
    # The Docker init script also does this, but only for POSTGRES_DB and only on first start.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE SCHEMA kb")
    op.execute(CREATE_DOCUMENTS)
    op.execute(CREATE_CHUNKS)
    for statement in (*COMMENTS, *INDEXES):
        op.execute(statement)


def downgrade() -> None:
    """Deletes the whole knowledge base. The vector extension stays: other schemas may use it."""
    op.execute("DROP TABLE kb.chunks")
    op.execute("DROP TABLE kb.documents")
    # No CASCADE: fail rather than delete something this migration did not create.
    op.execute("DROP SCHEMA kb")
