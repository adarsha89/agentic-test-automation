"""Super admins enable and disable accounts in the web app."""

from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    # IF NOT EXISTS: on a new database, 0001 makes the tables from today's models
    op.execute(
        "ALTER TABLE app.users ADD COLUMN IF NOT EXISTS super_admin boolean NOT NULL DEFAULT false"
    )
    # Who changed which account. Written by the function below; no other role can touch it.
    op.execute(
        "CREATE TABLE app.account_changes (id bigserial PRIMARY KEY, "
        "at timestamptz NOT NULL DEFAULT now(), actor uuid NOT NULL, actor_email text NOT NULL, "
        "account uuid NOT NULL, account_email text NOT NULL, enabled boolean NOT NULL)"
    )
    # The API still has no right to change `enabled` (0002). This function runs as the owner and
    # is its only way: for a super admin, one account at a time, and never for a super admin's
    # account, so nobody locks the last one out.
    op.execute("""
        CREATE FUNCTION app.set_account_enabled(actor_id uuid, account_id uuid, on_off boolean)
        RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp
        AS $$
        DECLARE
            by_email text;
            of_email text;
        BEGIN
            SELECT email INTO by_email FROM app.users
            WHERE id = actor_id AND super_admin AND enabled;
            IF by_email IS NULL THEN
                RAISE insufficient_privilege USING MESSAGE = 'only a super admin may do this';
            END IF;
            UPDATE app.users SET enabled = on_off
            WHERE id = account_id AND NOT super_admin RETURNING email INTO of_email;
            IF of_email IS NULL THEN
                RETURN false;
            END IF;
            INSERT INTO app.account_changes (actor, actor_email, account, account_email, enabled)
            VALUES (actor_id, by_email, account_id, of_email, on_off);
            RETURN true;
        END $$""")
    op.execute("REVOKE ALL ON FUNCTION app.set_account_enabled(uuid, uuid, boolean) FROM PUBLIC")
    op.execute("GRANT EXECUTE ON FUNCTION app.set_account_enabled(uuid, uuid, boolean) TO aqa_api")


def downgrade() -> None:
    op.execute("DROP FUNCTION app.set_account_enabled(uuid, uuid, boolean)")
    op.execute("DROP TABLE app.account_changes")
    op.execute("ALTER TABLE app.users DROP COLUMN super_admin")
