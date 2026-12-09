import pytest
from fastapi.testclient import TestClient

from tests.conftest import AppFactory, login

INFO = {"first_name": "Ada", "last_name": "Lovelace", "postal_code": "10115"}


def _checkout(client: TestClient) -> str:
    response = client.post("/checkout", data=INFO)
    assert response.headers["location"] == "/checkout/overview"
    return client.get("/checkout/overview").text


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"first_name": "  ", "last_name": "", "postal_code": ""}, "First Name is required"),
        ({"first_name": "Ada", "last_name": " ", "postal_code": ""}, "Last Name is required"),
        ({"first_name": "Ada", "last_name": "L", "postal_code": "  "}, "Postal Code is required"),
    ],
)
def test_required_fields_first_error_only(
    logged_in: TestClient, data: dict[str, str], message: str
) -> None:
    logged_in.post("/cart/sf-mug/add")
    response = logged_in.post("/checkout", data=data)
    assert response.status_code == 400
    assert response.text.count("is required") == 1
    assert f"Error: {message}" in response.text


def test_overview_shows_tax_half_up(logged_in: TestClient) -> None:
    logged_in.post("/cart/sf-mug/add")
    html = _checkout(logged_in)
    assert '<dd data-testid="tax">$0.80</dd>' in html
    assert '<dd data-testid="total">$10.79</dd>' in html


def test_tax_rounding_bug_changes_the_total(make_client: AppFactory) -> None:
    client = make_client(bugs=frozenset({"tax_rounding"}))
    login(client)
    client.post("/cart/sf-mug/add")
    html = _checkout(client)
    assert '<dd data-testid="total">$10.78</dd>' in html


def test_finish_places_order_with_fixed_clock_and_empties_cart(logged_in: TestClient) -> None:
    logged_in.post("/cart/sf-tee/add")
    logged_in.post("/cart/sf-tee/add")
    _checkout(logged_in)
    response = logged_in.post("/checkout/confirm")
    assert response.headers["location"] == "/checkout/complete"
    assert "Thank you for your order!" in logged_in.get("/checkout/complete").text
    orders = logged_in.get("/orders").text
    assert "2026-12-06 12:00 UTC" in orders
    assert "$34.54" in orders  # REQ-CHK-002 example: 2 x 15.99
    assert 'data-testid="cart-badge"' not in orders  # cart emptied, badge gone


def test_empty_cart_cannot_check_out(logged_in: TestClient) -> None:
    response = logged_in.post("/checkout", data=INFO)
    assert response.status_code == 400
    assert "Error: Your cart is empty" in response.text
    assert 'data-testid="orders-empty"' in logged_in.get("/orders").text


def test_confirm_without_information_step_goes_back(logged_in: TestClient) -> None:
    logged_in.post("/cart/sf-mug/add")
    assert logged_in.post("/checkout/confirm").headers["location"] == "/checkout"
