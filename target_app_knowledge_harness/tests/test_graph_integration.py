"""Real Neo4j. Uses the harness database and reloads it: run `app-knowledge index` afterwards."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from neo4j import Driver
from neo4j.exceptions import Neo4jError

from app_knowledge.config import get_settings
from app_knowledge.facts import Facts, Node
from app_knowledge.graph import KnowledgeGraph, QueryRejected, connect, load_facts
from app_knowledge.index import build_facts, read_sources

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.fixture
def driver() -> Iterator[Driver]:
    with connect(get_settings()) as driver:
        yield driver


@pytest.fixture
def graph(driver: Driver, root: Path) -> KnowledgeGraph:
    load_facts(driver, build_facts(read_sources(root / "target_app")))
    return KnowledgeGraph(driver, timeout_s=2)


def test_reload_removes_what_is_gone(driver: Driver, graph: KnowledgeGraph) -> None:
    only = Facts(nodes={"file:x": Node("file:x", "File", "x", "x")})
    load_facts(driver, only)
    load_facts(driver, only)
    assert graph.cypher("MATCH (n) RETURN n.key AS key") == [{"key": "file:x"}]


def test_search_handles_word_forms_and_lucene_syntax(graph: KnowledgeGraph) -> None:
    assert graph.search("carts", "Route")[0]["key"].startswith("route:")
    assert graph.search('AND ( " ~ */') == []


def test_an_element_brings_its_locator(graph: KnowledgeGraph) -> None:
    found = graph.describe('element:login.html:link "Cart"')
    assert found is not None
    assert found["entity"]["locator"] == "getByTestId('cart-link')"


def test_impact_reaches_the_test(graph: KnowledgeGraph) -> None:
    keys = {row["key"] for row in graph.impact("function:src/shop/routes.py::add")}
    assert "function:tests/test_cart.py::test_add" in keys


@pytest.mark.parametrize(
    "query",
    [
        "CREATE (:X)",
        "MATCH (n) DETACH DELETE n",
        "CALL () { CREATE (:X) } RETURN 1",
        "LOAD/**/ CSV FROM 'https://example.com/x' AS line RETURN line",
        "CALL db.labels()",
        "SHOW USERS",
    ],
)
def test_unsafe_cypher_is_rejected(graph: KnowledgeGraph, query: str) -> None:
    with pytest.raises(QueryRejected):
        graph.cypher(query)


def test_a_slow_query_is_stopped(graph: KnowledgeGraph) -> None:
    with pytest.raises(Neo4jError, match="[Tt]imeout|timed out|TimedOut"):
        graph.cypher("UNWIND range(1, 100000000) AS a UNWIND range(1, 1000) AS b RETURN count(*)")
