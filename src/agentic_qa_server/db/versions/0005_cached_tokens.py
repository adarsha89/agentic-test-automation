"""Cached input tokens of a run: they have their own price."""

from alembic import op

revision = "0005"
down_revision = "0004"


def upgrade() -> None:
    # IF NOT EXISTS: on a new database, 0001 makes the tables from today's models
    op.execute(
        "ALTER TABLE app.runs "
        "ADD COLUMN IF NOT EXISTS cache_read_tokens integer NOT NULL DEFAULT 0, "
        "ADD COLUMN IF NOT EXISTS cache_write_tokens integer NOT NULL DEFAULT 0"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE app.runs DROP COLUMN cache_read_tokens, DROP COLUMN cache_write_tokens")
