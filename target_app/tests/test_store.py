from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from shopflow_target.pricing import quote
from shopflow_target.store import EmptyCart, ProductNotFound, ShopStore, migrate_and_seed

PASSWORD = "store-test-password"
NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "missing" / "folder" / "shop.db"  # parent folders don't exist yet
    migrate_and_seed(path, PASSWORD)
    return path


def test_migrate_creates_parent_folder_and_is_idempotent(db_path: Path) -> None:
    migrate_and_seed(db_path, PASSWORD)  # second run: no duplicates, no error
    with ShopStore.connect(db_path) as store:
        assert len(store.products()) == 6


def test_authenticate(db_path: Path) -> None:
    with ShopStore.connect(db_path) as store:
        user = store.authenticate("standard_user", PASSWORD)
        assert user is not None
        assert not user.locked
        locked = store.authenticate("locked_out_user", PASSWORD)
        assert locked is not None
        assert locked.locked
        assert store.authenticate("standard_user", "wrong") is None
        assert store.authenticate("nobody", PASSWORD) is None


def test_sorting_with_name_tie_break(db_path: Path) -> None:
    with ShopStore.connect(db_path) as store:
        assert [p.name for p in store.products("name_asc")][:3] == [
            "Baseball Cap",
            "Classic T-Shirt",
            "Coffee Mug",
        ]
        assert store.products("name_desc")[0].name == "Zip Hoodie"
        # Coffee Mug and Sticker Pack both cost 9.99: name order breaks the tie.
        assert [p.name for p in store.products("price_asc")][:2] == ["Coffee Mug", "Sticker Pack"]
        assert [p.name for p in store.products("price_desc")][-2:] == ["Coffee Mug", "Sticker Pack"]


def test_cart_add_remove_and_unknown_sku(db_path: Path) -> None:
    with ShopStore.connect(db_path) as store:
        store.add_to_cart("standard_user", "sf-mug")
        store.add_to_cart("standard_user", "sf-mug")
        [line] = store.cart("standard_user")
        assert (line.product.sku, line.quantity, line.line_total) == ("sf-mug", 2, Decimal("19.98"))
        store.remove_from_cart("standard_user", "sf-mug")
        assert store.cart("standard_user") == []
        with pytest.raises(ProductNotFound):
            store.add_to_cart("standard_user", "no-such-sku")


def test_reset_cart_is_per_user(db_path: Path) -> None:
    with ShopStore.connect(db_path) as store:
        for user in ("standard_user", "automation_user_01"):
            store.add_to_cart(user, "sf-mug")
        store.reset_cart("standard_user")
        assert store.cart("standard_user") == []
        assert len(store.cart("automation_user_01")) == 1


def test_place_order_empties_cart(db_path: Path) -> None:
    with ShopStore.connect(db_path) as store:
        store.add_to_cart("standard_user", "sf-mug")
        order = store.place_order("standard_user", quote(Decimal("9.99")), NOW)
        assert store.cart("standard_user") == []
        [saved] = store.orders("standard_user")
        assert saved == order
        assert saved.total == Decimal("10.79")
        assert saved.created_at == NOW


def test_place_order_with_empty_cart_fails(db_path: Path) -> None:
    with ShopStore.connect(db_path) as store:
        with pytest.raises(EmptyCart):
            store.place_order("standard_user", quote(Decimal("0")), NOW)
        assert store.orders("standard_user") == []
