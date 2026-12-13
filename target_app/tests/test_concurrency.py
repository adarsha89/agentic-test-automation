"""Regression: overlapping requests returned 500 (sqlite3.ProgrammingError).

FastAPI may run a sync dependency's setup, the route and the dependency's cleanup on different
worker threads, so a request's connection has to work on a thread that didn't create it.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from shopflow_target.store import ShopStore, migrate_and_seed


def test_connection_works_across_threads(tmp_path: Path) -> None:
    """Deterministic: setup, use and cleanup each run on their own thread."""
    db_path = tmp_path / "shop.db"
    migrate_and_seed(db_path, "store-test-password")
    connection = ShopStore.connect(db_path)
    with (
        ThreadPoolExecutor(max_workers=1) as setup,
        ThreadPoolExecutor(max_workers=1) as route,
        ThreadPoolExecutor(max_workers=1) as cleanup,
    ):
        store = setup.submit(connection.__enter__).result()
        route.submit(store.add_to_cart, "standard_user", "sf-mug").result()
        cleanup.submit(connection.__exit__, None, None, None).result()

    with ShopStore.connect(db_path) as store:  # the cleanup thread committed
        assert [line.product.sku for line in store.cart("standard_user")] == ["sf-mug"]


def test_overlapping_inventory_requests_all_succeed(logged_in: TestClient) -> None:
    """The reported symptom, through the app. TestClient re-raises any server error."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: logged_in.get("/inventory"), range(80)))
    assert [r.status_code for r in responses] == [200] * 80
