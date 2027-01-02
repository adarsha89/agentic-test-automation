from pathlib import Path

import pytest

from app_knowledge.extract_python import CREATE, match_route, requirement_ids
from app_knowledge.facts import Edge, Facts
from app_knowledge.index import build_facts, read_sources


@pytest.fixture
def facts(root: Path) -> Facts:
    return build_facts(read_sources(root / "target_app"))


def test_env_file_is_never_read(root: Path) -> None:
    assert not any(".env" in path for path in read_sources(root / "target_app"))


@pytest.mark.parametrize(
    ("source", "type_", "target", "certain"),
    [
        ("route:GET /cart", "HANDLED_BY", "function:src/shop/routes.py::cart", True),
        (
            "function:src/shop/routes.py::cart",
            "DEPENDS_ON",
            "function:src/shop/routes.py::require_user",
            True,
        ),
        (
            "function:src/shop/routes.py::cart",
            "CALLS",
            "function:src/shop/store.py::Store.lines",
            False,
        ),
        ("function:src/shop/routes.py::cart", "MENTIONS", "requirement:REQ-CART-002", True),
        ("function:src/shop/routes.py::require_user", "REDIRECTS_TO", "route:GET /login", True),
        ("function:src/shop/routes.py::login_page", "RENDERS", "template:login.html", True),
        ("function:src/shop/store.py::Store.lines", "READS", "table:cart_items", True),
        ("function:src/shop/store.py::Store.clear", "WRITES", "table:cart_items", True),
        ("template:login.html", "HAS_TEST_ID", "testid:basket", True),
        ("template:login.html", "HAS_TEST_ID", "testid:cart-badge", True),
        ("template:login.html", "SUBMITS_TO", "route:POST /cart/{sku}/add", True),
        ("template:login.html", "HAS_ELEMENT", 'element:login.html:textbox "Quantity"', True),
        (
            'element:login.html:button "Add {name}"',
            "SUBMITS_TO",
            "route:POST /cart/{sku}/add",
            True,
        ),
        ('element:login.html:link "Cart"', "LINKS_TO", "route:GET /cart", True),
        ("function:tests/test_cart.py::test_add", "EXERCISES", "route:POST /cart/{sku}/add", True),
    ],
)
def test_relations(facts: Facts, source: str, type_: str, target: str, certain: bool) -> None:
    assert Edge(source, type_, target, certain) in facts.edges


def test_delete_is_not_also_a_read(facts: Facts) -> None:
    clear = "function:src/shop/store.py::Store.clear"
    assert Edge(clear, "READS", "table:cart_items") not in facts.edges


def test_prose_about_create_table_is_not_a_table() -> None:
    assert CREATE.findall("CREATE TABLE IF NOT EXISTS + idempotent seed") == []
    assert CREATE.findall("CREATE TABLE IF NOT EXISTS users (") == ["users"]


def test_line_numbers_survive_jinja_removal(facts: Facts) -> None:
    assert facts.nodes["testid:basket"].line_start == 3


def test_elements_have_locators_and_hidden_fields_are_left_out(facts: Facts) -> None:
    assert {n.name: n.locator for n in facts.nodes.values() if n.kind == "Element"} == {
        'textbox "Quantity"': "getByRole('textbox', { name: 'Quantity' })",
        'button "Put {name}"': "getByRole('button', { name: 'Put {name}' })",
        'button "Add {name}"': "getByRole('button', { name: 'Add {name}' })",
        'link "Cart"': "getByTestId('cart-link')",
    }


def test_requirement_range() -> None:
    assert requirement_ids("REQ-A-001..003") == {"REQ-A-001", "REQ-A-002", "REQ-A-003"}


def test_literal_route_wins() -> None:
    routes = [["GET", "/orders/{id}"], ["GET", "/orders/new"]]
    assert match_route("GET", "/orders/new", routes) == "route:GET /orders/new"
