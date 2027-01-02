"""The database setup for AWS, on an EMPTY PostgreSQL whose admin is no superuser, as on RDS:
SERVER_TEST_EMPTY_PG=127.0.0.1:55433 uv run pytest tests/server/test_db_setup.py"""

import os
import subprocess
import sys

import psycopg
import pytest

AT = os.environ.get("SERVER_TEST_EMPTY_PG", "")


def setup(api: str, *command: str) -> subprocess.CompletedProcess[str]:
    env = os.environ | {
        "ADMIN_USERNAME": "rds_admin",
        "ADMIN_PASSWORD": "admin",
        "API_DATABASE_URL": f"postgresql+psycopg://aqa_api:{api}@{AT}/agentic_qa",
        "WORKER_DATABASE_URL": f"postgresql+psycopg://aqa_worker:worker@{AT}/agentic_qa",
    }
    call = [sys.executable, "-m", "agentic_qa_server.db.setup", *command]
    return subprocess.run(call, env=env, capture_output=True, text=True)  # noqa: S603


@pytest.mark.skipif(not AT, reason="SERVER_TEST_EMPTY_PG is not set")
def test_setup_works_without_a_superuser_and_twice(socket_enabled: None) -> None:
    with psycopg.connect(f"postgresql://postgres:owner@{AT}/postgres", autocommit=True) as c:
        c.execute("CREATE ROLE rds_admin LOGIN CREATEROLE CREATEDB PASSWORD 'admin'")
    first = setup("one")
    assert first.returncode == 0, first.stderr
    again = setup("two", "list")  # also changes the API's password
    assert again.returncode == 0, again.stderr
    assert "one" not in first.stdout + first.stderr

    with psycopg.connect(f"postgresql://aqa_api:two@{AT}/agentic_qa") as c:
        assert c.execute("SELECT count(*) FROM app.users").fetchone() == (0,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("UPDATE app.users SET enabled = true")
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(f"postgresql://aqa_api:one@{AT}/agentic_qa")
    with psycopg.connect(f"postgresql://aqa_worker:worker@{AT}/agentic_qa") as c:
        c.execute("CREATE TABLE checkpoints.probe (id int)")  # the worker makes its own tables
