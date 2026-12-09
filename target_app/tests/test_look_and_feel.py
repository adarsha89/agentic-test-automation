"""Styling must never change what tests and agents see: roles, names, texts, test ids."""

import re

from fastapi.testclient import TestClient

from tests.conftest import login

LOGO = '<img src="/static/logo.svg" alt="" width="32" height="32">'


def test_stylesheet_and_logo_are_served_without_login(client: TestClient) -> None:
    css = client.get("/static/shopflow.css")
    logo = client.get("/static/logo.svg")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert logo.status_code == 200 and logo.headers["content-type"].startswith("image/svg+xml")
    assert "<script" not in logo.text  # an SVG can carry script: ours never does


def test_every_page_links_the_stylesheet_and_a_decorative_logo(client: TestClient) -> None:
    login(client)
    for path in ("/inventory", "/cart", "/orders", "/checkout"):
        html = client.get(path).text
        assert '<link rel="stylesheet" href="/static/shopflow.css">' in html
        # alt="": the logo is not in the accessibility tree; the brand text stays as it was
        assert (
            '<img src="/static/logo.svg" alt="" width="32" height="32"><strong>ShopFlow</strong>'
            in html
        )
        assert "<script" not in html


def test_only_the_login_page_gets_the_login_layout(client: TestClient) -> None:
    assert '<body class="page-login">' in client.get("/login").text
    login(client)
    assert '<body class="page-default">' in client.get("/inventory").text


def test_the_stylesheet_adds_no_text(client: TestClient) -> None:
    """CSS `content` text would join accessible names (and the agents' locators)."""
    css = client.get("/static/shopflow.css").text
    values = re.findall(r"(?<![-\w])content\s*:\s*([^;]+);", css)
    assert values == ['""']  # only the empty decorative banner
