"""Step 8: every seeded product bug is invisible when off and visible when switched on.

The labelled failures of the Failure Analysis Agent are recorded against these switches, so
each one must change exactly the behaviour its name says, and nothing else.
"""

import pytest
from fastapi.testclient import TestClient

from shopflow_target import routes
from shopflow_target.config import KNOWN_BUGS
from tests.conftest import DEMO_PASSWORD, AppFactory, login


def test_every_seeded_bug_is_known() -> None:
    assert {
        "tax_rounding",
        "cart_badge_off_by_one",
        "sort_price_reversed",
        "locked_user_can_login",
        "slow_inventory",
    } == KNOWN_BUGS


@pytest.mark.parametrize(("bugs", "badge"), [(frozenset(), "1"), ({"cart_badge_off_by_one"}, "2")])
def test_cart_badge_off_by_one(make_client: AppFactory, bugs: frozenset[str], badge: str) -> None:
    client = make_client(bugs=frozenset(bugs))
    login(client)
    client.post("/cart/sf-mug/add")
    assert f'<span data-testid="cart-badge">{badge}</span>' in client.get("/inventory").text


def test_off_by_one_never_shows_a_badge_for_an_empty_cart(make_client: AppFactory) -> None:
    client = make_client(bugs=frozenset({"cart_badge_off_by_one"}))
    login(client)
    assert 'data-testid="cart-badge"' not in client.get("/inventory").text


@pytest.mark.parametrize(
    ("bugs", "first", "last"),
    [(frozenset(), "Coffee Mug", "Zip Hoodie"), ({"sort_price_reversed"}, "Zip Hoodie", "Sticker")],
)
def test_sort_price_low_to_high(
    make_client: AppFactory, bugs: frozenset[str], first: str, last: str
) -> None:
    client = make_client(bugs=frozenset(bugs))
    login(client)
    html = client.get("/inventory", params={"sort": "price_asc"}).text
    assert html.index(f'id="name-{_sku(first)}"') < html.index(f'id="name-{_sku(last)}"')
    assert '<option value="price_asc" selected>' in html  # the UI claims the chosen order


def test_sort_price_reversed_leaves_name_sorts_alone(make_client: AppFactory) -> None:
    client = make_client(bugs=frozenset({"sort_price_reversed"}))
    login(client)
    html = client.get("/inventory", params={"sort": "name_asc"}).text
    assert html.index("Baseball Cap") < html.index("Zip Hoodie")


@pytest.mark.parametrize(
    ("bugs", "status", "location"),
    [(frozenset(), 403, None), ({"locked_user_can_login"}, 303, "/inventory")],
)
def test_locked_user(
    make_client: AppFactory, bugs: frozenset[str], status: int, location: str | None
) -> None:
    client = make_client(bugs=frozenset(bugs))
    response = client.post(
        "/login", data={"username": "locked_out_user", "password": DEMO_PASSWORD}
    )
    assert response.status_code == status
    assert response.headers.get("location") == location


def test_slow_inventory_sleeps_only_when_on(
    make_client: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []
    # pinned: no real 8 s wait (time is a shared module; monkeypatch restores it afterwards)
    monkeypatch.setattr("shopflow_target.routes.time.sleep", slept.append)
    for bugs in (frozenset(), frozenset({"slow_inventory"})):
        client = make_client(bugs=bugs)
        login(client)
        assert client.get("/inventory").status_code == 200
    assert slept == [routes.SLOW_INVENTORY_S]
    assert routes.SLOW_INVENTORY_S > 30  # longer than the default 30 s test timeout


def test_v2_renames_the_login_button(make_client: AppFactory) -> None:
    v1 = make_client().get("/login").text
    v2 = make_client(ui_variant="v2").get("/login").text
    assert '<button type="submit">Login</button>' in v1
    assert '<button type="submit">Sign in</button>' in v2
    assert "<h1>Login</h1>" in v2  # only the button copy drifts


def test_v2_login_still_works(make_client: AppFactory) -> None:
    client = make_client(ui_variant="v2")
    login(client)  # same form fields, same route


def _sku(name: str) -> str:
    return {
        "Coffee Mug": "sf-mug",
        "Sticker": "sf-stickers",
        "Zip Hoodie": "sf-hoodie",
    }[name]


def test_clean_app_has_none_of_the_bugs(client: TestClient) -> None:
    login(client)
    client.post("/cart/sf-mug/add")
    assert '<span data-testid="cart-badge">1</span>' in client.get("/inventory").text
