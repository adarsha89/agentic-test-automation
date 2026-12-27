"""Tables, row-level security, and the two roles' rights."""

from alembic import op

from agentic_qa_server.db.models import Base

revision = "0001"
down_revision = None

TENANT = ("members", "workspaces", "secrets", "uploads", "runs", "run_events", "audit")
ORG = "nullif(current_setting('app.org_id', true), '')::uuid"
USER = "nullif(current_setting('app.user_id', true), '')::uuid"
EMAIL = "nullif(current_setting('app.user_email', true), '')"


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS app")
    Base.metadata.create_all(op.get_bind())
    op.execute("CREATE UNIQUE INDEX members_once ON app.members (org_id, lower(email))")
    op.execute("CREATE UNIQUE INDEX secrets_once ON app.secrets (workspace_id, name)")
    op.execute("CREATE INDEX run_events_after ON app.run_events (run_id, id)")

    op.execute("GRANT USAGE ON SCHEMA app TO aqa_api, aqa_worker")
    op.execute("GRANT USAGE ON ALL SEQUENCES IN SCHEMA app TO aqa_api, aqa_worker")
    op.execute("GRANT SELECT, INSERT, UPDATE ON app.users TO aqa_api")
    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON app.orgs TO aqa_api")
    op.execute("GRANT SELECT ON app.orgs, app.members TO aqa_worker")
    for table in ("members", "workspaces", "uploads", "runs"):
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON app.{table} TO aqa_api")
    # The API stores and deletes secrets but can't read one back, not even encrypted.
    op.execute("GRANT INSERT, DELETE ON app.secrets TO aqa_api")
    op.execute(
        "GRANT SELECT (org_id, workspace_id, name, set_at, set_by) ON app.secrets TO aqa_api"
    )
    op.execute("GRANT SELECT ON app.secrets TO aqa_worker")
    op.execute("GRANT SELECT, UPDATE ON app.workspaces, app.runs TO aqa_worker")
    op.execute("GRANT SELECT, UPDATE, DELETE ON app.uploads TO aqa_worker")
    op.execute("GRANT SELECT, INSERT ON app.run_events, app.audit TO aqa_api, aqa_worker")

    for table in TENANT:
        op.execute(f"ALTER TABLE app.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE app.{table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant ON app.{table} "
            f"USING (org_id = {ORG}) WITH CHECK (org_id = {ORG})"
        )
    # A person sees their own memberships before an organisation is chosen, and their invites.
    op.execute(f"CREATE POLICY mine ON app.members FOR SELECT USING (user_id = {USER})")
    op.execute(
        "CREATE POLICY invited ON app.members FOR SELECT "
        f"USING (user_id IS NULL AND lower(email) = lower({EMAIL}))"
    )
    op.execute(
        "CREATE POLICY accept ON app.members FOR UPDATE "
        f"USING (user_id IS NULL AND lower(email) = lower({EMAIL})) WITH CHECK (user_id = {USER})"
    )
    op.execute("ALTER TABLE app.orgs ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE app.orgs FORCE ROW LEVEL SECURITY")
    op.execute(f"CREATE POLICY tenant ON app.orgs USING (id = {ORG}) WITH CHECK (id = {ORG})")
    op.execute(
        "CREATE POLICY mine ON app.orgs FOR SELECT "  # noqa: S608 (only constants)
        f"USING (id IN (SELECT org_id FROM app.members WHERE user_id = {USER}))"
    )
    # The workflow's checkpoints: they have no tenant column, so only the worker, which looks
    # up the run first, may open them.
    op.execute("CREATE SCHEMA IF NOT EXISTS checkpoints AUTHORIZATION aqa_worker")


def downgrade() -> None:
    op.execute("DROP SCHEMA IF EXISTS checkpoints CASCADE")
    op.execute("DROP SCHEMA IF EXISTS app CASCADE")
