"""sqlite3 repository: users, products, cart, orders. Every value goes through `?` placeholders."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from shopflow_target.pricing import Quote
from shopflow_target.security import hash_password, verify_password
from shopflow_target.seed import PRODUCTS, USERS

SortOrder = Literal["name_asc", "name_desc", "price_asc", "price_desc"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    locked        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS products (
    sku         TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    price       TEXT NOT NULL            -- Decimal as text, e.g. '9.99'
);
CREATE TABLE IF NOT EXISTS cart_items (
    username TEXT NOT NULL REFERENCES users(username),
    sku      TEXT NOT NULL REFERENCES products(sku),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (username, sku)
);
CREATE TABLE IF NOT EXISTS orders (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT NOT NULL REFERENCES users(username),
    item_total TEXT NOT NULL,
    tax        TEXT NOT NULL,
    total      TEXT NOT NULL,
    created_at TEXT NOT NULL             -- ISO 8601 from the injected clock
);
CREATE TABLE IF NOT EXISTS order_items (
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    sku        TEXT NOT NULL,
    name       TEXT NOT NULL,
    unit_price TEXT NOT NULL,
    quantity   INTEGER NOT NULL,
    PRIMARY KEY (order_id, sku)
);
"""


class ProductNotFound(LookupError):
    pass


class EmptyCart(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class User:
    username: str
    locked: bool


@dataclass(frozen=True, slots=True)
class Product:
    sku: str
    name: str
    description: str
    price: Decimal


@dataclass(frozen=True, slots=True)
class CartLine:
    product: Product
    quantity: int

    @property
    def line_total(self) -> Decimal:
        return self.product.price * self.quantity


@dataclass(frozen=True, slots=True)
class OrderLine:
    sku: str
    name: str
    unit_price: Decimal
    quantity: int


@dataclass(frozen=True, slots=True)
class Order:
    id: int
    created_at: datetime
    item_total: Decimal
    tax: Decimal
    total: Decimal
    lines: tuple[OrderLine, ...]


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    # Unknown users still pay for one scrypt call, so response time doesn't reveal
    # whether a username exists (REQ-AUTH-002).
    return hash_password("not-a-real-password")


def _product(row: sqlite3.Row) -> Product:
    return Product(
        sku=row["sku"],
        name=row["name"],
        description=row["description"],
        price=Decimal(row["price"]),
    )


class ShopStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @classmethod
    @contextmanager
    def connect(cls, db_path: Path) -> Iterator["ShopStore"]:
        # FastAPI may open, use and close one request's connection on different worker threads.
        # Safe without sqlite3's thread check: the steps run one after another and a
        # connection is never shared between requests.
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield cls(conn)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    # --- auth -----------------------------------------------------------------------------
    def authenticate(self, username: str, password: str) -> User | None:
        """None for an unknown user OR a wrong password (one generic error, REQ-AUTH-002)."""
        row = self._conn.execute(
            "SELECT username, password_hash, locked FROM users WHERE username = ?", (username,)
        ).fetchone()
        if row is None:
            verify_password(password, _dummy_hash())
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return User(username=row["username"], locked=bool(row["locked"]))

    # --- catalogue ------------------------------------------------------------------------
    def products(self, sort: SortOrder = "name_asc") -> list[Product]:
        rows = self._conn.execute("SELECT sku, name, description, price FROM products")
        items = sorted((_product(r) for r in rows), key=lambda p: p.name)
        if sort == "name_desc":
            return sorted(items, key=lambda p: p.name, reverse=True)
        if sort == "price_asc":
            return sorted(items, key=lambda p: p.price)  # stable: ties stay name A-Z
        if sort == "price_desc":
            return sorted(items, key=lambda p: p.price, reverse=True)  # stable as well
        return items

    def _require_product(self, sku: str) -> None:
        if self._conn.execute("SELECT 1 FROM products WHERE sku = ?", (sku,)).fetchone() is None:
            raise ProductNotFound(sku)

    # --- cart -----------------------------------------------------------------------------
    def add_to_cart(self, username: str, sku: str) -> None:
        self._require_product(sku)
        self._conn.execute(
            "INSERT INTO cart_items (username, sku, quantity) VALUES (?, ?, 1) "
            "ON CONFLICT (username, sku) DO UPDATE SET quantity = quantity + 1",
            (username, sku),
        )

    def remove_from_cart(self, username: str, sku: str) -> None:
        self._require_product(sku)
        self._conn.execute("DELETE FROM cart_items WHERE username = ? AND sku = ?", (username, sku))

    def reset_cart(self, username: str) -> None:
        """Removes every product. An empty cart stays empty: no error."""
        self._conn.execute("DELETE FROM cart_items WHERE username = ?", (username,))

    def cart(self, username: str) -> list[CartLine]:
        rows = self._conn.execute(
            "SELECT p.sku, p.name, p.description, p.price, c.quantity "
            "FROM cart_items c JOIN products p ON p.sku = c.sku "
            "WHERE c.username = ? ORDER BY p.name",
            (username,),
        )
        return [CartLine(product=_product(r), quantity=r["quantity"]) for r in rows]

    # --- orders ---------------------------------------------------------------------------
    def place_order(self, username: str, quote: Quote, now: datetime) -> Order:
        lines = self.cart(username)
        if not lines:
            raise EmptyCart(username)
        cur = self._conn.execute(
            "INSERT INTO orders (username, item_total, tax, total, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (username, str(quote.item_total), str(quote.tax), str(quote.total), now.isoformat()),
        )
        order_id = cur.lastrowid
        assert order_id is not None  # noqa: S101 - sqlite3 always sets it after an INSERT
        self._conn.executemany(
            "INSERT INTO order_items (order_id, sku, name, unit_price, quantity) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                (order_id, ln.product.sku, ln.product.name, str(ln.product.price), ln.quantity)
                for ln in lines
            ],
        )
        self._conn.execute("DELETE FROM cart_items WHERE username = ?", (username,))
        return Order(
            id=order_id,
            created_at=now,
            item_total=quote.item_total,
            tax=quote.tax,
            total=quote.total,
            lines=tuple(
                OrderLine(ln.product.sku, ln.product.name, ln.product.price, ln.quantity)
                for ln in lines
            ),
        )

    def orders(self, username: str) -> list[Order]:
        rows = self._conn.execute(
            "SELECT id, item_total, tax, total, created_at FROM orders "
            "WHERE username = ? ORDER BY id DESC",
            (username,),
        ).fetchall()
        result: list[Order] = []
        for row in rows:
            items = self._conn.execute(
                "SELECT sku, name, unit_price, quantity FROM order_items "
                "WHERE order_id = ? ORDER BY name",
                (row["id"],),
            )
            result.append(
                Order(
                    id=row["id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    item_total=Decimal(row["item_total"]),
                    tax=Decimal(row["tax"]),
                    total=Decimal(row["total"]),
                    lines=tuple(
                        OrderLine(i["sku"], i["name"], Decimal(i["unit_price"]), i["quantity"])
                        for i in items
                    ),
                )
            )
        return result


def migrate_and_seed(db_path: Path, demo_password: str) -> None:
    """CREATE TABLE IF NOT EXISTS + idempotent seed. Safe to call on every start."""
    db_path.parent.mkdir(parents=True, exist_ok=True)  # per-run e2e DB folders don't exist yet
    with ShopStore.connect(db_path) as store:
        conn = store._conn
        conn.executescript(_SCHEMA)
        for user in USERS:
            if conn.execute("SELECT 1 FROM users WHERE username = ?", (user.username,)).fetchone():
                continue  # keep existing rows (and skip an unneeded scrypt call)
            conn.execute(
                "INSERT INTO users (username, password_hash, locked) VALUES (?, ?, ?) "
                "ON CONFLICT (username) DO NOTHING",
                (user.username, hash_password(demo_password), int(user.locked)),
            )
        conn.executemany(
            "INSERT INTO products (sku, name, description, price) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (sku) DO NOTHING",
            [(p.sku, p.name, p.description, str(p.price)) for p in PRODUCTS],
        )
