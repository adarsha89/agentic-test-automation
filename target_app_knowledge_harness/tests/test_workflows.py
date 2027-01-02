from pathlib import Path

import pytest

from app_knowledge.config import get_settings
from app_knowledge.facts import Facts, Node
from app_knowledge.graph import KnowledgeGraph, connect, load_facts
from app_knowledge.workflows import Step, Workflow, WorkflowError, add_workflows, read_workflows

OPEN = Step(
    name="Open", page="home.html", element='base.html:link "Cart"', next_page="cart.html", expects="x"
)
PAY = Step(
    name="Pay",
    page="cart.html",
    element='cart.html:button "Pay"',
    next_page="done.html",
    writes=["orders"],
    expects="x",
)


@pytest.fixture
def facts() -> Facts:
    """home -> cart -> done. The cart link is in base.html; Pay redirects and writes orders."""
    facts = Facts()
    for source, type_, target in [
        ("template:home.html", "EXTENDS", "template:base.html"),
        ("template:base.html", "HAS_ELEMENT", 'element:base.html:link "Cart"'),
        ('element:base.html:link "Cart"', "LINKS_TO", "route:GET /cart"),
        ("route:GET /cart", "HANDLED_BY", "function:cart"),
        ("function:cart", "RENDERS", "template:cart.html"),
        ("template:cart.html", "HAS_ELEMENT", 'element:cart.html:button "Pay"'),
        ('element:cart.html:button "Pay"', "SUBMITS_TO", "route:POST /pay"),
        ("route:POST /pay", "HANDLED_BY", "function:pay"),
        ("function:pay", "CALLS", "function:place_order"),
        ("function:place_order", "WRITES", "table:orders"),
        ("function:pay", "REDIRECTS_TO", "route:GET /done"),
        ("route:GET /done", "HANDLED_BY", "function:done"),
        ("function:done", "RENDERS", "template:done.html"),
    ]:
        for key in (source, target):
            kind, name = key.split(":", 1)
            facts.add(Node(key, kind.capitalize(), name))
        facts.link(source, type_, target)
    return facts


def buy(*steps: Step) -> list[Workflow]:
    return [Workflow(slug="buy", name="Buy", goal="Buy it", steps=list(steps))]


def test_a_matching_workflow_is_linked(facts: Facts) -> None:
    add_workflows(facts, buy(OPEN, PAY))
    added = {(e.source, e.type, e.target) for e in facts.edges if e.source.startswith(("work", "step"))}
    assert added == {
        ("workflow:buy", "HAS_STEP", "step:buy/01"),
        ("workflow:buy", "HAS_STEP", "step:buy/02"),
        ("step:buy/01", "USES", 'element:base.html:link "Cart"'),
        ("step:buy/01", "CALLS_ROUTE", "route:GET /cart"),
        ("step:buy/02", "USES", 'element:cart.html:button "Pay"'),
        ("step:buy/02", "CALLS_ROUTE", "route:POST /pay"),
    }


@pytest.mark.parametrize(
    ("steps", "problem"),
    [
        ([PAY.model_copy(update={"element": "gone"})], "no element 'gone'"),
        ([PAY.model_copy(update={"page": "home.html"})], "isn't on home.html"),
        ([PAY.model_copy(update={"next_page": "home.html"})], "not home.html"),
        ([PAY.model_copy(update={"writes": []})], "writes ['orders'], not []"),
        ([PAY, OPEN], "the step before ends on done.html"),
    ],
)
def test_a_mismatch_is_named_and_adds_nothing(facts: Facts, steps: list[Step], problem: str) -> None:
    before = set(facts.nodes)
    with pytest.raises(WorkflowError) as error:
        add_workflows(facts, buy(*steps))
    assert problem in str(error.value)
    assert set(facts.nodes) == before


def test_a_misspelled_field_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "buy.toml").write_text('name = "Buy"\ngaol = "x"\n')
    with pytest.raises(ValueError, match="gaol"):
        read_workflows(tmp_path)


@pytest.mark.integration
@pytest.mark.enable_socket
def test_impact_names_the_workflow_but_not_earlier_steps(facts: Facts) -> None:
    add_workflows(facts, buy(OPEN, PAY))
    with connect(get_settings()) as driver:
        load_facts(driver, facts)
        keys = {row["key"] for row in KnowledgeGraph(driver).impact("table:orders", depth=5)}
    assert {"step:buy/02", "workflow:buy"} <= keys
    assert "step:buy/01" not in keys
