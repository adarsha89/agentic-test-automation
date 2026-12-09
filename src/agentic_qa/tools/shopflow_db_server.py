"""Read-only MCP server over ShopFlow's SQLite DB (Step 11c, D63). Written by us, on purpose.

Least privilege IS the tool list: two named lookups, no SQL text in, no password hash out.
- the DB is opened with a `file:...?mode=ro` URI: SQLite itself refuses every write
- `PRAGMA query_only = ON` as a second lock on the same connection
- each tool runs ONE fixed, parameterised query over an allow-listed table and columns

    uv run python -m agentic_qa.tools.shopflow_db_server target_app/.data/shopflow.db
"""

import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

# table -> the only columns any tool may read (no users.password_hash)
ALLOWED_COLUMNS: dict[str, tuple[str, ...]] = {
    "users": ("username", "locked"),
    "products": ("sku", "name", "price"),
}
_NAME = re.compile(r"^[\w .'-]{1,64}$")


class DbAccessError(ValueError):
    pass


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():  # mode=ro never creates a file, but say so clearly
        raise DbAccessError(f"no database at {db_path}")
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


def _select(conn: sqlite3.Connection, table: str, key: str, value: str) -> dict[str, Any] | None:
    columns = ALLOWED_COLUMNS[table]  # KeyError = a code bug: tables are never user input
    if key not in columns:
        raise DbAccessError(f"{key} is not an allowed column of {table}")
    if not _NAME.fullmatch(value):
        raise DbAccessError("a name is 1-64 letters, digits, spaces or . ' -")
    sql = f"SELECT {', '.join(columns)} FROM {table} WHERE {key} = ?"  # noqa: S608 (allow-listed)
    row = conn.execute(sql, (value,)).fetchone()
    return dict(row) if row else None


def user_exists(conn: sqlite3.Connection, username: str) -> dict[str, Any]:
    row = _select(conn, "users", "username", username)
    if row is None:
        return {"username": username, "exists": False, "locked": None}
    return {"username": username, "exists": True, "locked": bool(row["locked"])}


def product_by_name(conn: sqlite3.Connection, name: str) -> dict[str, Any]:
    row = _select(conn, "products", "name", name)
    return {"name": name, "exists": row is not None, **({"product": row} if row else {})}


def build_server(db_path: Path) -> FastMCP:
    conn = connect_read_only(db_path)
    server = FastMCP("shopflow-db")

    @server.tool(name="user_exists")
    def _user_exists(username: str) -> dict[str, Any]:
        """Does a ShopFlow user exist in the seed data, and is it locked?"""
        return user_exists(conn, username)

    @server.tool(name="product_by_name")
    def _product_by_name(name: str) -> dict[str, Any]:
        """A ShopFlow product by its exact display name (sku, name, price)."""
        return product_by_name(conn, name)

    return server


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise SystemExit("usage: python -m agentic_qa.tools.shopflow_db_server <db path>")
    build_server(Path(argv[0])).run("stdio")


if __name__ == "__main__":
    main(sys.argv[1:])
