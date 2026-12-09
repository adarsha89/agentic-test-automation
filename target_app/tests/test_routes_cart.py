from fastapi.testclient import TestClient


def test_add_to_cart_shows_badge_and_remove_button(logged_in: TestClient) -> None:
    assert 'data-testid="cart-badge"' not in logged_in.get("/inventory").text  # empty: no badge
    response = logged_in.post("/cart/sf-mug/add")
    assert response.status_code == 303
    html = logged_in.get("/inventory").text
    assert '<span data-testid="cart-badge">1</span>' in html
    assert "Remove Coffee Mug from cart" in html
    assert "Add Sticker Pack to cart" in html


def test_remove_from_cart_page_returns_to_cart(logged_in: TestClient) -> None:
    logged_in.post("/cart/sf-mug/add")
    response = logged_in.post("/cart/sf-mug/remove", data={"return_to": "/cart"})
    assert response.headers["location"] == "/cart"
    assert 'data-testid="cart-empty"' in logged_in.get("/cart").text


def test_remove_rejects_redirects_off_the_allow_list(logged_in: TestClient) -> None:
    response = logged_in.post("/cart/sf-mug/remove", data={"return_to": "https://evil.test"})
    assert response.status_code == 422


def test_unknown_sku_is_404(logged_in: TestClient) -> None:
    assert logged_in.post("/cart/no-such-sku/add").status_code == 404
    assert logged_in.post("/cart/no-such-sku/remove").status_code == 404


def test_invalid_sort_is_422(logged_in: TestClient) -> None:
    assert logged_in.get("/inventory", params={"sort": "random"}).status_code == 422


def test_sort_price_desc(logged_in: TestClient) -> None:
    html = logged_in.get("/inventory", params={"sort": "price_desc"}).text
    assert html.index("Zip Hoodie") < html.index("Water Bottle") < html.index("Coffee Mug")


def test_product_names_are_escaped(logged_in: TestClient) -> None:
    # Jinja2 autoescaping: the page must never contain raw markup from data.
    assert "<script" not in logged_in.get("/inventory").text
