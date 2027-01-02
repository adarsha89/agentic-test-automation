"""The graph as plain data. No Neo4j and no parsing in here."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Node:
    key: str  # unique, stable, readable: "route:GET /cart"
    kind: str  # becomes the second label: Route, Function, ...
    name: str
    path: str = ""  # relative to target_app, e.g. src/shopflow_target/routes.py
    line_start: int = 0
    line_end: int = 0
    text: str = ""  # what full-text search sees
    locator: str = ""  # Element only: a Playwright locator, {name} parts still to fill in


@dataclass(frozen=True, slots=True)
class Edge:
    source: str
    type: str
    target: str
    certain: bool = True  # False: matched by name only


@dataclass(slots=True)
class Facts:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: set[Edge] = field(default_factory=set)
    file_hashes: dict[str, str] = field(default_factory=dict)

    def add(self, node: Node) -> str:
        self.nodes.setdefault(node.key, node)
        return node.key

    def link(self, source: str, type_: str, target: str, *, certain: bool = True) -> None:
        self.edges.add(Edge(source, type_, target, certain))
