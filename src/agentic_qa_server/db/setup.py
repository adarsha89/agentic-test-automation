"""The database on AWS: roles, database, migrations. Safe to run again; it runs inside the
network, as infra/up.sh and infra/accounts.sh start it.

    python -m agentic_qa_server.db.setup                     # at every start of the app
    python -m agentic_qa_server.db.setup list                # as agentic_qa_server.accounts

What deploy/local/postgres-init.sh does here, without a superuser: RDS gives nobody that right.
The owner's password is new each time and never stored, so no one can use that role later."""

import os
import secrets
import sys

import psycopg
from psycopg import sql
from sqlalchemy.engine import URL, make_url

DATABASE = "agentic_qa"


def prepare(admin: URL, api: URL, worker: URL) -> URL:
    """Creates or updates everything; returns the owner's address."""
    owner = admin.set(username="aqa_owner", password=secrets.token_urlsafe(32), database=DATABASE)
    with psycopg.connect(_plain(admin), autocommit=True) as connection:

        def run(text: str, **names: str) -> None:
            parts = {k: sql.Identifier(v) for k, v in names.items()}
            connection.execute(sql.SQL(text).format(**parts))

        for role in (owner, api, worker):
            name = str(role.username)
            known = connection.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [name])
            verb = "ALTER" if known.fetchone() else "CREATE"
            connection.execute(
                sql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(name), sql.Literal(str(role.password))
                )
            )
        run("GRANT {worker} TO {owner}", worker="aqa_worker", owner="aqa_owner")
        run("GRANT {owner} TO CURRENT_USER WITH SET TRUE, INHERIT TRUE", owner="aqa_owner")
        known = connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", [DATABASE])
        if not known.fetchone():
            run("CREATE DATABASE {db} OWNER {owner}", db=DATABASE, owner="aqa_owner")
    with psycopg.connect(_plain(owner), autocommit=True) as connection:
        connection.execute("REVOKE ALL ON DATABASE agentic_qa FROM PUBLIC")
        connection.execute("GRANT CONNECT ON DATABASE agentic_qa TO aqa_api, aqa_worker")
    return owner


def _plain(url: URL) -> str:
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


def main() -> int:
    api = make_url(os.environ["API_DATABASE_URL"])
    worker = make_url(os.environ["WORKER_DATABASE_URL"])
    admin = api.set(
        username=os.environ["ADMIN_USERNAME"],
        password=os.environ["ADMIN_PASSWORD"],
        database="postgres",
    )
    owner = prepare(admin, api, worker)
    os.environ["SERVER_DATABASE_URL"] = owner.render_as_string(hide_password=False)

    from agentic_qa_server import accounts  # they read SERVER_DATABASE_URL
    from agentic_qa_server.db import migrate

    migrate.main()
    return accounts.main(sys.argv[1:]) if len(sys.argv) > 1 else 0


if __name__ == "__main__":
    sys.exit(main())
