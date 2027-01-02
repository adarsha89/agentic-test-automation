from pathlib import Path

import pytest

from app_knowledge import cli
from app_knowledge.app_map import app_map
from app_knowledge.config import Settings
from app_knowledge.facts import Facts, Node
from app_knowledge.index import read_sources


@pytest.fixture
def facts() -> Facts:
    """A cart page with one link and one heading, a one-step journey, and things to leave out."""
    facts = Facts()
    for key, kind, name, text in [
        ("template:cart.html", "Template", "cart.html", "<h1>template source</h1>"),
        ("template:base.html", "Template", "base.html", ""),
        ("route:GET /cart", "Route", "GET /cart", ""),
        ("route:GET /checkout", "Route", "GET /checkout", ""),
        ("function:cart", "Function", "cart", "def cart(): secret_logic()"),
        ("element:link", "Element", 'link "Checkout"', ""),
        ("element:heading", "Element", 'heading "Your cart"', ""),
        ("bug:tax_rounding", "SeededBug", "tax_rounding", "tax truncated"),
        ("workflow:buy", "Workflow", "Buy", "goal"),
        ("step:buy/01", "Step", "Start checkout", "Expects: an empty form."),
    ]:
        facts.add(Node(key, kind, name, text=text))
    for edge in [
        ("route:GET /cart", "HANDLED_BY", "function:cart"),
        ("function:cart", "RENDERS", "template:cart.html"),
        ("function:cart", "CHECKS_BUG", "bug:tax_rounding"),
        ("template:cart.html", "HAS_ELEMENT", "element:link"),
        ("template:cart.html", "HAS_ELEMENT", "element:heading"),
        ("element:link", "LINKS_TO", "route:GET /checkout"),
        ("workflow:buy", "HAS_STEP", "step:buy/01"),
        ("step:buy/01", "USES", "element:link"),
    ]:
        facts.link(*edge)
    return facts


def test_the_map_is_navigation_only(facts: Facts) -> None:
    """The exact text: no code, bug, template source or expected result can slip in."""
    assert app_map(facts) == (
        "Page base.html: shared layout\n"
        "\n"
        "Page cart.html: /cart\n"
        '- heading "Your cart"\n'
        '- link "Checkout" -> GET /checkout\n'
        "\n"
        "Journey: Buy\n"
        '1. Start checkout: link "Checkout"'
    )


def test_the_map_command_needs_no_database(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_database(settings: Settings) -> None:
        raise AssertionError("map must not connect to Neo4j")

    settings = Settings(_env_file=None, target_dir=root / "target_app", neo4j_password="not-used")  # noqa: S106
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "connect", no_database)
    monkeypatch.setattr(cli, "HARNESS_ROOT", root)  # no workflows folder
    monkeypatch.setattr("sys.argv", ["app-knowledge", "map"])
    assert cli.main() == 0
    assert '- link "Cart" -> GET /cart' in capsys.readouterr().out


def test_the_saved_map_is_up_to_date() -> None:
    """The parent's explorer reads this file. How to write it again: guidance.md, step 10."""
    target = cli.HARNESS_ROOT.parent / "target_app"
    fresh = app_map(cli._facts(read_sources(target)))
    assert (target / "app_map.md").read_text("utf-8").strip() == fresh
