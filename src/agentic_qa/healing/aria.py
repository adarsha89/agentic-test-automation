"""Parse an ARIA snapshot (Playwright's YAML text) into nodes. Pure: no I/O, no model.

Formats seen (Playwright 1.65.2 error-context.md and Playwright MCP, 2026-12-08):

    - navigation "Main":                 role + name, children follow (trailing colon)
      - link "Cart 1":
        - /url: /cart                    a property of the parent (/url, /placeholder)
    - heading "Products" [level=1]       attributes in brackets ([ref=e3] in MCP snapshots)
    - paragraph: $12.50                  role + text
    - text: Sort by                      a bare text node
    - generic [ref=e2]: "1"              text may be quoted
"""

import re
from dataclasses import dataclass, field

_YAML = re.compile(r"```yaml\n(.*?)```", re.S)
_LINE = re.compile(
    r'^(?P<indent> *)- (?P<role>[a-z]+)(?: "(?P<name>(?:[^"\\]|\\.)*)")?'
    r"(?P<attrs>(?: \[[^\]]+\])*)(?::(?: (?P<text>.*))?)?$"
)
_PROP = re.compile(r"^(?P<indent> *)- /(?P<key>[a-z]+): (?P<value>.*)$")
_REF = re.compile(r"\[ref=([a-z0-9]+)\]")
# Containers worth scoping to (self-healing.md §3.4 phase B): named landmarks and groups.
CONTAINER_ROLES = frozenset(
    {"article", "region", "navigation", "dialog", "form", "listitem", "row", "banner",
     "main", "complementary", "contentinfo", "group", "table", "list", "search"}
)  # fmt: skip


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return re.sub(r"\\(.)", r"\1", text)


@dataclass(frozen=True)
class AriaNode:
    index: int  # position in the snapshot
    role: str
    name: str = ""  # accessible name ("" if none)
    text: str = ""  # inline text after the colon
    ref: str = ""  # [ref=e10] in MCP snapshots, "" in error-context.md
    placeholder: str = ""
    selected: bool = False  # [selected]: the chosen option of a select
    depth: int = 0
    parent: int | None = None
    # named container ancestors, outermost first: (("navigation", "Main"), ("link", "Cart 1"))
    path: tuple[tuple[str, str], ...] = field(default=())

    @property
    def label(self) -> str:
        """What a user reads on it: the name, else the text."""
        return self.name or self.text

    @property
    def container(self) -> tuple[str, str] | None:
        """The nearest named container ancestor (role in CONTAINER_ROLES)."""
        return next((c for c in reversed(self.path) if c[0] in CONTAINER_ROLES), None)


def snapshot_yaml(text: str) -> str:
    """The YAML of a snapshot: the first ```yaml block of a markdown file, else the text."""
    _, has_page, page_part = text.partition("# Page snapshot")
    blocks = _YAML.findall(page_part if has_page else text)
    return blocks[0] if blocks else text


def parse(text: str) -> list[AriaNode]:
    raw: list[dict[str, object]] = []
    stack: list[tuple[int, int]] = []  # (depth, index into raw)
    for line in snapshot_yaml(text).splitlines():
        if prop := _PROP.match(line):
            if prop["key"] == "placeholder" and stack:
                raw[stack[-1][1]]["placeholder"] = _unquote(prop["value"])
            continue
        m = _LINE.match(line)
        if m is None:
            continue
        depth = len(m["indent"]) // 2
        while stack and stack[-1][0] >= depth:
            stack.pop()
        parent = stack[-1][1] if stack else None
        ref = _REF.search(m["attrs"] or "")
        raw.append(
            {
                "role": m["role"],
                "name": _unquote(f'"{m["name"]}"') if m["name"] is not None else "",
                "text": _unquote(m["text"] or ""),
                "ref": ref.group(1) if ref else "",
                "placeholder": "",
                "selected": "[selected]" in (m["attrs"] or ""),
                "depth": depth,
                "parent": parent,
            }
        )
        stack.append((depth, len(raw) - 1))
    nodes: list[AriaNode] = []
    for i, r in enumerate(raw):
        path: list[tuple[str, str]] = []
        p = r["parent"]
        while isinstance(p, int):
            parent_node = raw[p]
            if parent_node["name"]:
                path.append((str(parent_node["role"]), str(parent_node["name"])))
            p = parent_node["parent"]
        nodes.append(
            AriaNode(
                index=i,
                role=str(r["role"]),
                name=str(r["name"]),
                text=str(r["text"]),
                ref=str(r["ref"]),
                placeholder=str(r["placeholder"]),
                selected=r["selected"] is True,
                depth=int(str(r["depth"])),
                parent=r["parent"] if isinstance(r["parent"], int) else None,
                path=tuple(reversed(path)),
            )
        )
    return nodes


def is_full_page(text: str) -> bool:
    """error-context.md has the whole page only when the locator matched nothing."""
    return any(n.role in {"main", "banner"} for n in parse(text))
