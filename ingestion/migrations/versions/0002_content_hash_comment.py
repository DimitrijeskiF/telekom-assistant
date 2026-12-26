"""Correct the comment of content_hash: it is a hash of the normalized text, not of the file."""

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.execute(
        "COMMENT ON COLUMN kb.documents.content_hash IS 'SHA-256 of the normalized text, in hex'"
    )


def downgrade() -> None:
    op.execute(
        "COMMENT ON COLUMN kb.documents.content_hash IS 'SHA-256 of the source file, in hex'"
    )
