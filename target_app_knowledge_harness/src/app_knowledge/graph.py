"""All Neo4j access: one write path (load_facts), everything else read-only."""

import re
from collections import defaultdict
from typing import Any
from uuid import uuid4

from neo4j import READ_ACCESS, Driver, GraphDatabase, ManagedTransaction, Query

from app_knowledge.config import Settings
from app_knowledge.facts import Facts

KINDS = {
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
}
SCHEMA = (
    "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE",
    # english: "rounded" also finds "rounding"
    "CREATE FULLTEXT INDEX entity_text IF NOT EXISTS FOR (n:Entity) ON EACH [n.words, n.text] "
    "OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}",
)
# Cypher parts that reach outside the graph or run other code, by their EXPLAIN operator name.
FORBIDDEN_OPERATORS = ("LoadCSV", "ProcedureCall")


class QueryRejected(ValueError):
    pass


def split_words(name: str) -> str:
    """tax_rounding -> tax rounding, ShopStore.place_order -> Shop Store place order"""
    return re.sub(r"[\W_]+|(?<=[a-z])(?=[A-Z])", " ", name).strip()


def connect(settings: Settings) -> Driver:
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
    )
    driver.verify_connectivity()  # fail here, not in the middle of an agent run
    return driver


def load_facts(driver: Driver, facts: Facts) -> None:
    """One transaction: readers see the old graph or the new one, never a mix."""
    for statement in SCHEMA:  # schema changes can't share a transaction with data
        driver.execute_query(statement)
    with driver.session() as session:
        session.execute_write(_replace, facts, uuid4().hex)
    driver.execute_query("CALL db.awaitIndexes(30)")


def _replace(tx: ManagedTransaction, facts: Facts, run: str) -> None:
    nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for n in facts.nodes.values():
        nodes[n.kind].append(
            {
                "key": n.key,
                "kind": n.kind,
                "name": n.name,
                "path": n.path,
                "words": split_words(n.name),
                "text": n.text,
                "locator": n.locator or None,  # null: Neo4j stores no property
                "line_start": n.line_start,
                "line_end": n.line_end,
                "sha256": facts.file_hashes.get(n.path, ""),
                "run": run,
            }
        )
    for kind, rows in nodes.items():  # a label can't be a parameter: kind comes from our own code
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        tx.run(
            f"UNWIND $rows AS row MERGE (n:Entity {{key: row.key}}) SET n = row, n:{kind}",
            rows=rows,
        )
    tx.run("MATCH (:Entity)-[r]->(:Entity) DELETE r")
    edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in facts.edges:
        edges[e.type].append({"source": e.source, "target": e.target, "certain": e.certain})
    for type_, rows in edges.items():
        if not re.fullmatch(r"[A-Z_]+", type_):
            raise ValueError(f"bad edge type {type_}")
        tx.run(
            f"UNWIND $rows AS row MATCH (a:Entity {{key: row.source}}), (b:Entity {{key: row.target}}) "
            f"CREATE (a)-[:{type_} {{certain: row.certain}}]->(b)",
            rows=rows,
        )
    tx.run("MATCH (n:Entity) WHERE n.run <> $run DETACH DELETE n", run=run)


class KnowledgeGraph:
    """The read side. Every method opens a READ session with a timeout and a row limit."""

    def __init__(self, driver: Driver, *, timeout_s: float = 5.0, max_rows: int = 50) -> None:
        self._driver, self._timeout, self._max_rows = driver, timeout_s, max_rows

    def _read(self, cypher: str, **parameters: Any) -> list[dict[str, Any]]:
        with self._driver.session(default_access_mode=READ_ACCESS) as session:
            result = session.run(Query(cypher, timeout=self._timeout), parameters)
            return [record.data() for record in result.fetch(self._max_rows)]

    def search(self, text: str, kind: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        words = re.findall(r"\w+", text)  # drops Lucene syntax: AND, *, ~, / and quotes break queries
        if not words:
            return []
        return self._read(
            "CALL db.index.fulltext.queryNodes('entity_text', $query) YIELD node, score "
            "WHERE $kind IS NULL OR node.kind = $kind "
            "RETURN node.key AS key, node.kind AS kind, node.path AS path, "
            "node.line_start AS line_start, node.line_end AS line_end, round(score, 2) AS score "
            "ORDER BY score DESC LIMIT $limit",
            query=" ".join(f'"{w}"' for w in words),
            kind=kind,
            limit=min(limit, self._max_rows),
        )

    def describe(self, key: str) -> dict[str, Any] | None:
        rows = self._read(
            "MATCH (n:Entity {key: $key}) "
            "RETURN n {.key, .kind, .path, .line_start, .line_end, .locator} AS entity, "
            "[(n)-[r]->(m) | {type: type(r), key: m.key, certain: r.certain}] AS outgoing, "
            "[(n)<-[r]-(m) | {type: type(r), key: m.key, certain: r.certain}] AS incoming",
            key=key,
        )
        return rows[0] if rows else None

    def impact(self, key: str, depth: int = 3) -> list[dict[str, Any]]:
        """Everything that reaches `key`: what could break, and which tests cover it."""
        depth = max(1, min(int(depth), 5))  # a path length can't be a parameter, so force an int
        return self._read(
            f"MATCH path = (a:Entity)-[*1..{depth}]->(:Entity {{key: $key}}) "
            "WHERE NOT a:File AND none(r IN relationships(path) WHERE type(r) = 'DEFINES') "
            "WITH a, path ORDER BY length(path) "
            "WITH a, head(collect(path)) AS path "
            "RETURN a.key AS key, a.kind AS kind, a.path AS path, a.line_start AS line_start, "
            "length(path) AS distance, [r IN relationships(path) | type(r)] AS via, "
            "all(r IN relationships(path) WHERE r.certain) AS certain "
            "ORDER BY distance, key",
            key=key,
        )

    def cypher(self, query: str) -> list[dict[str, Any]]:
        """A query written by the model. Checked by the database's own planner, not by a regex."""
        with self._driver.session(default_access_mode=READ_ACCESS) as session:
            summary = session.run(Query("EXPLAIN " + query, timeout=self._timeout)).consume()
        if summary.query_type != "r":
            raise QueryRejected(f"only read queries are allowed (this one is {summary.query_type!r})")
        if bad := [op for op in _operators(summary.plan) if op.startswith(FORBIDDEN_OPERATORS)]:
            raise QueryRejected(f"not allowed here: {', '.join(bad)}")
        return self._read(query)

    def file_hashes(self) -> dict[str, str]:
        with self._driver.session(default_access_mode=READ_ACCESS) as session:
            rows = session.run("MATCH (f:File) RETURN f.path AS path, f.sha256 AS sha256")
            return {row["path"]: row["sha256"] for row in rows}


def _operators(plan: Any) -> list[str]:
    if not plan:
        return []
    return [
        plan["operatorType"],
        *(op for child in plan.get("children", []) for op in _operators(child)),
    ]
