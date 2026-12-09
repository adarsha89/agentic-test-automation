from fastapi.testclient import TestClient

from shopflow_target.routes import LOCKED_OUT, LOGGED_OUT, LOGIN_FAILED, LOGIN_SUCCESS
from tests.conftest import DEMO_PASSWORD, login


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_login_page_has_labelled_inputs(client: TestClient) -> None:
    html = client.get("/login").text
    assert '<label for="username">Username</label>' in html
    assert '<label for="password">Password</label>' in html


def test_valid_login_redirects_to_products(client: TestClient) -> None:
    login(client)
    page = client.get("/inventory")
    assert page.status_code == 200
    assert "<h1>Products</h1>" in page.text


def test_wrong_password_and_unknown_user_get_the_same_error(client: TestClient) -> None:
    wrong = client.post("/login", data={"username": "standard_user", "password": "nope"})
    unknown = client.post("/login", data={"username": "nobody", "password": DEMO_PASSWORD})
    for response in (wrong, unknown):
        assert response.status_code == 401
        assert LOGIN_FAILED in response.text


def test_locked_out_user_is_blocked(client: TestClient) -> None:
    response = client.post(
        "/login", data={"username": "locked_out_user", "password": DEMO_PASSWORD}
    )
    assert response.status_code == 403
    assert LOCKED_OUT in response.text
    assert client.get("/inventory").status_code == 303  # no session was created


def test_missing_form_field_is_422(client: TestClient) -> None:
    assert client.post("/login", data={"username": "standard_user"}).status_code == 422


def test_protected_pages_redirect_anonymous_users(client: TestClient) -> None:
    for path in ("/inventory", "/cart", "/checkout", "/orders"):
        response = client.get(path)
        assert response.status_code == 303
        assert response.headers["location"] == "/login"


def test_logout_ends_the_session(logged_in: TestClient) -> None:
    response = logged_in.post("/logout")
    assert response.headers["location"] == "/login"
    assert logged_in.get("/inventory").status_code == 303


FLASH = '<p role="status" data-testid="flash-message">'


def test_login_success_message_shows_once_on_the_products_page(client: TestClient) -> None:
    login(client)
    first = client.get("/inventory").text
    assert f"{FLASH}{LOGIN_SUCCESS.format(username='standard_user')}</p>" in first
    assert FLASH not in client.get("/inventory").text  # one-time: gone on reload


def test_logout_message_shows_once_on_the_login_page(logged_in: TestClient) -> None:
    logged_in.get("/inventory")  # consume the login message
    logged_in.post("/logout")
    page = logged_in.get("/login").text
    assert f"{FLASH}{LOGGED_OUT}</p>" in page
    assert FLASH not in logged_in.get("/login").text
    assert logged_in.get("/inventory").status_code == 303  # still logged out


def test_failed_login_shows_no_success_message(client: TestClient) -> None:
    response = client.post("/login", data={"username": "standard_user", "password": "nope"})
    assert FLASH not in response.text
    assert FLASH not in client.get("/login").text
