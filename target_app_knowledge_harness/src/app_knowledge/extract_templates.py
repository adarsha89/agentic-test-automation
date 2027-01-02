"""Jinja templates -> facts: inheritance, test ids, elements with locators, links and forms."""

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from itertools import product

from app_knowledge.extract_python import match_route, requirement_ids
from app_knowledge.facts import Facts, Node

EXTENDS = re.compile(r'{%\s*extends\s+"([^"]+)"')
SET = re.compile(r"{%\s*set\s+(\w+)\s*=(.*?)%}")
LITERAL = re.compile(r'(==\s*)?"([^"]*)"')
EXPRESSION = re.compile(r"{{\s*(.*?)\s*}}")
SLOT = re.compile(r"\{(\w+)\}")

NAMED_BY_TEXT = {"a": "link", "button": "button"} | {f"h{n}": "heading" for n in range(1, 7)}
FIELDS = {"input": "textbox", "select": "combobox", "textarea": "textbox"}
INPUT_ROLES = {"checkbox": "checkbox", "radio": "radio", "submit": "button", "number": "spinbutton"}
REGIONS = {"section": "region", "nav": "navigation", "article": "article"}


def _choices(expression: str) -> list[str]:
    """ "a" if variant == "v2" else "b": the values are a and b, not the compared v2."""
    return [value for compared, value in LITERAL.findall(expression) if not compared]


def _plain_html(source: str) -> tuple[str, dict[str, list[str]]]:
    """Remove Jinja but keep every newline, so line numbers stay right.
    Also returns the values each {slot} can have, when the template itself lists them."""
    source = re.sub(r"{#.*?#}", lambda m: "\n" * m.group(0).count("\n"), source, flags=re.S)
    slots = {name: _choices(expression) for name, expression in SET.findall(source)}

    def slot(match: re.Match[str]) -> str:
        expression = match.group(1)
        if re.fullmatch(r"[\w.]+", expression):  # line.product.sku -> {sku}, as in a route path
            return "{" + expression.split(".")[-1] + "}"
        if " if " in expression and (values := _choices(expression)):
            name = f"choice{len(slots)}"
            slots[name] = values
            return "{" + name + "}"
        return ""

    source = re.sub(r"{%.*?%}", lambda m: "\n" * m.group(0).count("\n"), source, flags=re.S)
    return EXPRESSION.sub(slot, source), slots


def _expand(text: str, slots: dict[str, list[str]]) -> list[str]:
    """ "Add {name} to {target}" -> one text per known value of target; {name} stays."""
    known = [name for name in dict.fromkeys(SLOT.findall(text)) if slots.get(name)]
    expanded = []
    for values in product(*(slots[name] for name in known)):
        chosen = dict(zip(known, values, strict=True))
        expanded.append(SLOT.sub(lambda m, c=chosen: c.get(m[1], m[0]), text))  # type: ignore[misc]
    return expanded


@dataclass(slots=True)
class _Element:
    role: str
    line: int
    attrs: dict[str, str]
    target: tuple[str, str, str] | None = None  # edge type, method, url
    text: str = ""


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.test_ids: list[tuple[str, int]] = []
        self.targets: list[tuple[str, str, str]] = []
        self.elements: list[_Element] = []
        self.labels: dict[str, _Element] = {}  # field id -> its <label>
        self._form: tuple[str, str, str] | None = None
        self._open: list[tuple[str, _Element]] = []  # elements whose text is being read

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        line = self.getpos()[0]
        if test_id := values.get("data-testid"):
            self.test_ids.append((test_id, line))
        target = None
        if tag == "a" and "href" in values:
            target = ("LINKS_TO", "GET", values["href"])
            self.targets.append(target)
        if tag == "form":
            self._form = (
                "SUBMITS_TO",
                values.get("method", "get").upper(),
                values.get("action", ""),
            )
            self.targets.append(self._form)
        if tag == "button" and values.get("type", "submit") == "submit":
            target = self._form
        role = NAMED_BY_TEXT.get(tag) or FIELDS.get(tag) or REGIONS.get(tag)
        if tag == "input":
            role = INPUT_ROLES.get(values.get("type", "text"), role)
        if tag == "label":
            self.labels[values.get("for", "")] = element = _Element("", line, values)
        elif role and values.get("type") != "hidden":
            element = _Element(values.get("role") or role, line, values, target)
            self.elements.append(element)
        else:
            return
        if tag == "label" or tag in NAMED_BY_TEXT:
            self._open.append((tag, element))

    def handle_data(self, data: str) -> None:
        for _, element in self._open:
            element.text += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "form":
            self._form = None
        if self._open and self._open[-1][0] == tag:
            self._open.pop()

    def name_of(self, element: _Element) -> str:
        """The accessible name, in the browser's order: labelledby, aria-label, <label>, own text."""
        by_id = {e.attrs["id"]: e.text for e in self.elements if "id" in e.attrs}
        label = self.labels.get(element.attrs.get("id", ""))
        name = (
            by_id.get(element.attrs.get("aria-labelledby", ""))
            or element.attrs.get("aria-label")
            or (label.text if label else "")
            or element.text
        )
        return " ".join(name.split())


def _locator(role: str, name: str, test_id: str) -> str:
    if test_id:
        return f"getByTestId('{test_id}')"
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    return f"getByRole('{role}', {{ name: '{escaped}' }})"


def _add_elements(
    page: _Page,
    path: str,
    template: str,
    slots: dict[str, list[str]],
    facts: Facts,
    routes: list[list[str]],
) -> None:
    for element in page.elements:
        test_ids = _expand(element.attrs.get("data-testid", ""), slots)
        for name in _expand(page.name_of(element), slots):
            if not name:  # nothing to find it by; its test id, if any, is a TestId node
                continue
            title = f'{element.role} "{name}"'
            key = facts.add(
                Node(
                    f"element:{path.rsplit('/', 1)[-1]}:{title}",
                    "Element",
                    title,
                    path,
                    element.line,
                    element.line,
                    title,
                    # Several possible test ids: only the running app knows which, so use the role.
                    _locator(element.role, name, test_ids[0] if len(test_ids) == 1 else ""),
                )
            )
            facts.link(template, "HAS_ELEMENT", key)
            if element.target:
                edge, method, url = element.target
                if route := match_route(method, url, routes):
                    facts.link(key, edge, route)


def extract_templates(sources: dict[str, str], facts: Facts) -> None:
    routes = [n.name.split(" ", 1) for n in facts.nodes.values() if n.kind == "Route"]
    for path, source in sources.items():
        file_name = path.rsplit("/", 1)[-1]
        key = facts.add(
            Node(f"template:{file_name}", "Template", file_name, path, 1, source.count("\n"), source)
        )
        facts.link(f"file:{path}", "DEFINES", key)
        for parent in EXTENDS.findall(source):
            facts.link(key, "EXTENDS", f"template:{parent}")
        for req in requirement_ids(source):
            facts.add(Node(f"requirement:{req}", "Requirement", req, text=req))
            facts.link(key, "MENTIONS", f"requirement:{req}")
        html, slots = _plain_html(source)
        page = _Page()
        page.feed(html)
        for test_id, line in page.test_ids:
            for value in _expand(test_id, slots):
                facts.add(Node(f"testid:{value}", "TestId", value, path, line, line, f"test id {value}"))
                facts.link(key, "HAS_TEST_ID", f"testid:{value}")
        for edge, method, url in page.targets:
            if route := match_route(method, url, routes):
                facts.link(key, edge, route)
        _add_elements(page, path, key, slots, facts, routes)
