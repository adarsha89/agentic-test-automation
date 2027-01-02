"""Agent tools: thin wrappers that turn graph results, and failures, into text."""

import json
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from neo4j.exceptions import Neo4jError

from app_knowledge.graph import KnowledgeGraph, QueryRejected

Kind = Literal[
    "File",
    "Class",
    "Function",
    "Test",
    "Route",
    "Template",
    "TestId",
    "Element",
    "Table",
    "Requirement",
    "SeededBug",
    "Workflow",
    "Step",
]
MAX_CHARS = 12_000


def _text(rows: Any) -> str:
    text = json.dumps(rows, ensure_ascii=False, default=str)
    if len(text) > MAX_CHARS:
        return text[:MAX_CHARS] + " ...cut: ask a narrower question"
    return text


def _virtual(row: dict[str, Any]) -> dict[str, Any]:
    """src/x.py -> /target_app/src/x.py, the path read_file understands."""
    return {**row, "path": f"/target_app/{row['path']}"} if row.get("path") else row


def make_graph_tools(graph: KnowledgeGraph) -> list[BaseTool]:
    @tool
    def search_graph(query: str, kind: Kind | None = None) -> str:
        """Find entities of the app by words. Start here when you don't know an entity's key.
        Returns keys, file paths and line numbers. `kind` limits the search to one type."""
        rows = graph.search(query, kind)
        return _text([_virtual(r) for r in rows]) if rows else "No match. Try other words."

    @tool
    def describe_entity(key: str) -> str:
        """One entity and every direct relation, in and out. `key` must be copied from a result,
        e.g. "route:GET /cart". certain=false: matched by method name, so confirm it in the code."""
        found = graph.describe(key)
        if found is None:
            return f"No entity {key!r}. Use search_graph to find the exact key."
        return _text({**found, "entity": _virtual(found["entity"])})

    @tool
    def find_impact(key: str, depth: int = 3) -> str:
        """Everything that depends on an entity, directly or not: callers, routes, pages and tests.
        Use it for "what breaks if X changes" and "which tests cover X"."""
        rows = graph.impact(key, depth)
        return _text([_virtual(r) for r in rows]) if rows else f"Nothing depends on {key!r}, or no such key."

    @tool
    def query_graph(cypher: str) -> str:
        """Run one read-only Cypher query, for counts and patterns the other tools can't express.
        Nodes: (:Entity:<Kind> {key, name, path, line_start, line_end}). Kinds: File, Class,
        Function, Test, Route, Template, TestId, Element, Table, Requirement, SeededBug.
        Relations: File-DEFINES->*, Route-HANDLED_BY->Function, Function-CALLS->Function,
        Function-DEPENDS_ON->Function, Function-RENDERS->Template, Function-REDIRECTS_TO->Route,
        Function-READS|WRITES->Table, *-CHECKS_BUG->SeededBug, *-MENTIONS->Requirement,
        Template-EXTENDS->Template, Template-HAS_TEST_ID->TestId, Template-LINKS_TO|SUBMITS_TO->Route,
        Template-HAS_ELEMENT->Element, Element-LINKS_TO|SUBMITS_TO->Route,
        Test-EXERCISES->Route, Test-CHECKS_TEST_ID->TestId.
        Element.locator is a Playwright locator; {parts} in braces must be filled in. All of a page's:
        MATCH (:Template {name: "cart.html"})-[:EXTENDS*0..1]->()-[:HAS_ELEMENT]->(e)
        RETURN e.name, e.locator
        Also kinds Workflow and Step: Workflow-HAS_STEP->Step, Step-USES->Element, Step-CALLS_ROUTE->Route.
        Step.text holds its page, needs and expected result. A customer journey in order:
        MATCH (:Workflow {key: "workflow:buy-a-product"})-[:HAS_STEP]->(s)-[:USES]->(e)
        RETURN s.name, s.text, e.locator ORDER BY s.key"""
        try:
            return _text(graph.cypher(cypher))
        except (QueryRejected, Neo4jError) as error:  # the model can correct its own query
            return f"Query failed: {str(error)[:500]}"

    tools: list[BaseTool | Callable[..., Any]] = [
        search_graph,
        describe_entity,
        find_impact,
        query_graph,
    ]
    return tools  # type: ignore[return-value]
