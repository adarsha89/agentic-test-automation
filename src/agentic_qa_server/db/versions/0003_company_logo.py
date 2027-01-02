"""An organisation can have a logo."""

from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    # IF NOT EXISTS: on a new database, 0001 makes the tables from today's models
    op.execute("ALTER TABLE app.orgs ADD COLUMN IF NOT EXISTS logo text")


def downgrade() -> None:
    op.execute("ALTER TABLE app.orgs DROP COLUMN logo")
