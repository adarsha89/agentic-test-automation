"""New accounts are disabled until an operator enables them. Existing ones keep working."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    # IF NOT EXISTS: on a new database, 0001 makes the tables from today's models
    op.execute(
        "ALTER TABLE app.users ADD COLUMN IF NOT EXISTS enabled boolean NOT NULL DEFAULT false"
    )
    op.execute("UPDATE app.users SET enabled = true")
    # The API registers people, but can't enable anyone, not even through a bug.
    op.execute("REVOKE INSERT, UPDATE ON app.users FROM aqa_api")
    op.execute("GRANT INSERT (id, subject, email, name, created_at) ON app.users TO aqa_api")
    op.execute("GRANT UPDATE (email, name) ON app.users TO aqa_api")


def downgrade() -> None:
    op.execute("REVOKE INSERT, UPDATE ON app.users FROM aqa_api")
    op.execute("GRANT INSERT, UPDATE ON app.users TO aqa_api")
    op.execute("ALTER TABLE app.users DROP COLUMN enabled")
