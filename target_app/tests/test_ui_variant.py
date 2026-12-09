from fastapi.testclient import TestClient

from tests.conftest import AppFactory, login


def test_v1_uses_cart_wording(logged_in: TestClient) -> None:
    logged_in.post("/cart/sf-mug/add")
    html = logged_in.get("/inventory").text
    assert "Add Sticker Pack to cart" in html
    assert 'data-testid="cart-badge"' in html


def test_v2_is_cosmetic_drift_only(make_client: AppFactory) -> None:
    client = make_client(ui_variant="v2")
    login(client)
    response = client.post("/cart/sf-mug/add")  # same route, same behaviour
    assert response.status_code == 303
    html = client.get("/inventory").text
    assert "Add Sticker Pack to basket" in html
    assert '<span data-testid="basket-count">1</span>' in html
    assert "to cart" not in html
    assert 'data-testid="cart-badge"' not in html
