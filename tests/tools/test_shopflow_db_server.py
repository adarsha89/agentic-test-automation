import json
import sqlite3
from pathlib import Path

import pytest

from agentic_qa.config import Settings
from agentic_qa.tools import mcp_servers
from agentic_qa.tools.mcp_client import ToolBoundaryError, open_tools
from agentic_qa.tools.shopflow_db_server import (
    DbAccessError,
    _select,
    build_server,
    connect_read_only,
    product_by_name,
    user_exists,
)


@pytest.fixture
def seed_db(tmp_path: Path) -> Path:
    """ShopFlow's tables (the columns these tools touch) with the seed users and a product."""
    path = tmp_path / "shopflow.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            "CREATE TABLE users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,"
            " locked INTEGER NOT NULL DEFAULT 0);"
            "CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE,"
            " description TEXT NOT NULL, price TEXT NOT NULL);"
            "INSERT INTO users VALUES ('standard_user', 'scrypt$hash-a', 0),"
            " ('locked_out_user', 'scrypt$hash-b', 1);"
            "INSERT INTO products VALUES ('sf-mug', 'Coffee Mug', 'A mug.', '9.99');"
        )
    return path


def test_the_connection_refuses_every_write(seed_db: Path) -> None:
    conn = connect_read_only(seed_db)
    for sql in (
        "INSERT INTO users VALUES ('x', 'h', 0)",
        "UPDATE users SET locked = 0",
        "DELETE FROM users",
        "CREATE TABLE t (a)",
    ):
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(sql)


def test_a_missing_db_is_not_created(tmp_path: Path) -> None:
    with pytest.raises(DbAccessError, match="no database"):
        connect_read_only(tmp_path / "nope.db")
    assert not (tmp_path / "nope.db").exists()


def test_user_facts(seed_db: Path) -> None:
    conn = connect_read_only(seed_db)
    assert user_exists(conn, "standard_user") == {
        "username": "standard_user",
        "exists": True,
        "locked": False,
    }
    assert user_exists(conn, "locked_out_user")["locked"] is True
    assert user_exists(conn, "standard_usr") == {
        "username": "standard_usr",
        "exists": False,
        "locked": None,
    }


def test_no_password_hash_ever_leaves(seed_db: Path) -> None:
    conn = connect_read_only(seed_db)
    answers = [user_exists(conn, "standard_user"), product_by_name(conn, "Coffee Mug")]
    assert "scrypt$" not in json.dumps(answers)
    with pytest.raises(DbAccessError, match="password_hash is not an allowed column"):
        _select(conn, "users", "password_hash", "x")


@pytest.mark.parametrize("value", ["x' OR '1'='1", "a;DROP TABLE users", "", "x" * 65])
def test_odd_values_are_refused(seed_db: Path, value: str) -> None:
    with pytest.raises(DbAccessError):
        user_exists(connect_read_only(seed_db), value)


def test_a_quote_in_a_name_stays_data(seed_db: Path) -> None:
    assert user_exists(connect_read_only(seed_db), "o'brien")["exists"] is False


async def test_the_server_offers_exactly_two_tools_and_no_sql(seed_db: Path) -> None:
    server = build_server(seed_db)
    tools = await server.list_tools()
    assert {t.name for t in tools} == mcp_servers.DB_TOOLS
    params = {p for t in tools for p in t.inputSchema.get("properties", {})}
    assert params == {"username", "name"}  # nothing takes SQL


@pytest.mark.integration
async def test_over_stdio(seed_db: Path, tmp_path: Path) -> None:
    """The real server process over stdio, through the client's allow-list."""
    settings = Settings(target_db_path=seed_db)
    async with open_tools(
        mcp_servers.db_server(settings),
        allowed=mcp_servers.DB_TOOLS,
        required=mcp_servers.DB_TOOLS,
    ) as db:
        answer = json.loads(await db.call("user_exists", {"username": "locked_out_user"}))
        assert answer["exists"] is True and answer["locked"] is True
        with pytest.raises(ToolBoundaryError):
            await db.call("run_sql", {"sql": "DELETE FROM users"})
