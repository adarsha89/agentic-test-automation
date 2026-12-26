"""The team repo's page objects as locator DATA (D90): parse, render back, patch one.

Only a constructor assignment `this.<name> = <receiver>.getBy…(…)…;` is understood, with
<receiver> = `page` or `this.page`, string literals only, and these chains (the shapes our
LocatorSpec models, so match / candidates / render_locator / the probe work unchanged):

    getByX(…)                                  target
    getByX(…).filter({ hasText: '…' })         target + has_text
    getByW(…)[.filter({ hasText | has })].getByX(…)[.filter({ hasText })]   within + target

Anything else (locator('css'), xpath, nth/first, template strings, variables, getters,
locators built in methods) is kept as an element with `reason` set: never healed.

A patch replaces exactly the expression's bytes with render_locator(new spec, receiver);
everything else in the file stays byte-for-byte the same, and the result must parse back to
the same elements with only that one spec changed (check_repo_patch).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError
from tree_sitter import Node

from agentic_qa.automation.pages import render_locator
from agentic_qa.automation_repo.chunking import _parser
from agentic_qa.state import Locator, LocatorSpec

_GET_BY: dict[str, str] = {
    "getByRole": "role",
    "getByText": "text",
    "getByLabel": "label",
    "getByPlaceholder": "placeholder",
    "getByAltText": "alt_text",
    "getByTitle": "title",
    "getByTestId": "test_id",
}
_RECEIVERS = frozenset({"page", "this.page"})
_ESCAPE = re.compile(r"\\(.)")


class Unsupported(ValueError):
    """Not a locator shape this module models: the element is never healed."""


class RepoPatchError(ValueError):
    """The patch is not exactly one element's locator expression."""


@dataclass(frozen=True)
class RepoElement:
    page_path: str  # copy-relative: pages/shopflow/login.page.ts
    class_name: str  # LoginPage
    name: str  # loginButton
    spec: LocatorSpec | None  # None: unsupported (reason says why)
    receiver: str  # page | this.page
    start: int  # byte range of the expression in the file
    end: int
    line: int  # 1-based line of the assignment
    reason: str = ""

    @property
    def qualified(self) -> str:
        return f"{self.class_name}.{self.name}"


def _text(node: Node, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8")


def _string(node: Node, src: bytes) -> str:
    if node.type != "string":
        raise Unsupported(f"{_text(node, src)[:40]} is not a string literal")
    return _ESCAPE.sub(r"\1", _text(node, src)[1:-1])


def _options(node: Node, src: bytes) -> dict[str, Any]:
    if node.type != "object":
        raise Unsupported("options are not an object literal")
    out: dict[str, Any] = {}
    for pair in node.named_children:
        key, value = pair.child_by_field_name("key"), pair.child_by_field_name("value")
        if pair.type != "pair" or key is None or value is None:
            raise Unsupported("unsupported option")
        name = _text(key, src)
        if value.type in ("true", "false"):
            out[name] = value.type == "true"
        elif value.type == "string":
            out[name] = _string(value, src)
        elif name == "has":
            out[name] = value  # a nested getBy… call: parsed by the caller
        else:
            raise Unsupported(f"option {name} is not a literal")
    return out


def _links(expr: Node, src: bytes) -> tuple[str, list[tuple[str, list[Node]]]]:
    """`page.getByRole('x').filter({...}).getByLabel('y')` -> ('page', [(method, args)])."""
    links: list[tuple[str, list[Node]]] = []
    node = expr
    while node.type == "call_expression":
        function, args = node.child_by_field_name("function"), node.child_by_field_name("arguments")
        if function is None or args is None or function.type != "member_expression":
            raise Unsupported("not a method call chain")
        prop, obj = function.child_by_field_name("property"), function.child_by_field_name("object")
        if prop is None or obj is None:
            raise Unsupported("not a method call chain")
        links.append((_text(prop, src), list(args.named_children)))
        node = obj
    receiver = _text(node, src)
    if receiver not in _RECEIVERS:
        raise Unsupported(f"the chain starts at {receiver!r}, not page / this.page")
    return receiver, list(reversed(links))


def _locator(method: str, args: list[Node], src: bytes) -> Locator:
    strategy = _GET_BY.get(method)
    if strategy is None:
        raise Unsupported(f"{method}() is not a getBy… locator")
    if not args or len(args) > 2:
        raise Unsupported(f"{method}() takes a value and optional options")
    value = _string(args[0], src)
    options = _options(args[1], src) if len(args) == 2 else {}
    if set(options) - {"name", "exact"} or (strategy != "role" and "name" in options):
        raise Unsupported(f"{method}() options {sorted(options)} are not modelled")
    fields: dict[str, Any] = {strategy: value, "exact": bool(options.get("exact", False))}
    if "name" in options:
        fields["name"] = options["name"]
    try:
        return Locator.model_validate(fields)
    except ValidationError as exc:
        raise Unsupported(f"{method}(): {exc.errors()[0]['msg']}") from exc


def _single_get_by(node: Node, src: bytes) -> Locator:
    receiver, links = _links(node, src)
    if len(links) != 1:
        raise Unsupported("has: must be one getBy… call")
    return _locator(links[0][0], links[0][1], src)


def to_spec(expr: Node, src: bytes) -> tuple[str, LocatorSpec]:
    receiver, links = _links(expr, src)
    getbys = [i for i, (m, _) in enumerate(links) if m != "filter"]
    if not getbys or len(getbys) > 2 or getbys[0] != 0:
        raise Unsupported("one or two getBy… calls, starting the chain")
    spec: dict[str, Any] = {}
    target_at = getbys[-1]
    if len(getbys) == 2:
        spec["within"] = _locator(*links[0], src)
        for method, args in links[1:target_at]:  # filters on the container
            options = _options(args[0], src) if len(args) == 1 else {}
            if set(options) == {"hasText"} and "within_has_text" not in spec:
                spec["within_has_text"] = options["hasText"]
            elif set(options) == {"has"} and "within_has" not in spec:
                spec["within_has"] = _single_get_by(options["has"], src)
            else:
                raise Unsupported(f"{method}({sorted(options)}) on the container")
    spec["target"] = _locator(*links[target_at], src)
    after = links[target_at + 1 :]
    if after:
        options = _options(after[0][1][0], src) if len(after) == 1 and after[0][1] else {}
        if set(options) != {"hasText"}:
            raise Unsupported("only .filter({ hasText }) may follow the target")
        spec["has_text"] = options["hasText"]
    try:
        return receiver, LocatorSpec.model_validate(spec)
    except ValidationError as exc:
        raise Unsupported(exc.errors()[0]["msg"]) from exc


def parse_locator(expression: str) -> LocatorSpec:
    """One locator as Playwright prints it, without a receiver: getByRole('button', …).
    Raises Unsupported for anything LocatorSpec can't model."""
    src = f"page.{expression}".encode()
    root = _parser().parse(src).root_node
    statement = root.named_children[0] if len(root.named_children) == 1 else None
    if root.has_error or statement is None or statement.type != "expression_statement":
        raise Unsupported("not one locator expression")
    return to_spec(statement.named_children[0], src)[1]


def _constructor_body(cls: Node) -> Node | None:
    body = cls.child_by_field_name("body")
    for member in body.named_children if body else []:
        name = member.child_by_field_name("name")
        if member.type == "method_definition" and name and name.text == b"constructor":
            return member.child_by_field_name("body")
    return None


def parse_page_file(page_path: str, source: str) -> list[RepoElement]:
    """Every `this.x = …` of every class constructor in the file."""
    src = source.encode("utf-8")
    tree = _parser().parse(src)
    out: list[RepoElement] = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type != "class_declaration":
            stack.extend(reversed(node.named_children))
            continue
        name_node = node.child_by_field_name("name")
        body = _constructor_body(node)
        if name_node is None or body is None:
            continue
        for statement in body.named_children:
            assign = statement.named_children[0] if statement.named_children else None
            if statement.type != "expression_statement" or assign is None:
                continue
            left, right = assign.child_by_field_name("left"), assign.child_by_field_name("right")
            if assign.type != "assignment_expression" or left is None or right is None:
                continue
            if not _text(left, src).startswith("this."):
                continue
            member = _text(left, src).removeprefix("this.")
            spec: LocatorSpec | None = None
            receiver, reason = "", ""
            try:
                receiver, spec = to_spec(right, src)
            except Unsupported as exc:
                reason = str(exc)
            out.append(
                RepoElement(
                    page_path=page_path,
                    class_name=_text(name_node, src),
                    name=member,
                    spec=spec,
                    receiver=receiver,
                    start=right.start_byte,
                    end=right.end_byte,
                    line=statement.start_point.row + 1,
                    reason=reason,
                )
            )
    return out


def printed(element: RepoElement) -> str | None:
    """How Playwright prints this element's locator in an error (receiver "")."""
    return render_locator(element.spec, "") if element.spec is not None else None


def patch_source(source: str, element: RepoElement, new: LocatorSpec) -> str:
    src = source.encode("utf-8")
    expression = render_locator(new, element.receiver).encode("utf-8")
    return (src[: element.start] + expression + src[element.end :]).decode("utf-8")


def check_repo_patch(
    page_path: str, old_source: str, new_source: str, element: RepoElement, new: LocatorSpec
) -> None:
    """The new file parses to the same elements; only `element`'s spec changed, to `new`;
    every byte outside that one expression is unchanged (§4.4 scope, D90)."""
    if _parser().parse(new_source.encode("utf-8")).root_node.has_error:
        raise RepoPatchError("the patched file does not parse")
    before = {e.qualified: e for e in parse_page_file(page_path, old_source)}
    after = {e.qualified: e for e in parse_page_file(page_path, new_source)}
    if before.keys() != after.keys():
        raise RepoPatchError("the patch changed the page's elements")
    changed = [q for q in before if before[q].spec != after[q].spec]
    if changed != [element.qualified] or after[element.qualified].spec != new:
        raise RepoPatchError(f"the patch changed {changed}, not only {element.qualified}")
    old_b, new_b = old_source.encode("utf-8"), new_source.encode("utf-8")
    tail = len(old_b) - element.end
    if (
        new_b[: element.start] != old_b[: element.start]
        or new_b[len(new_b) - tail :] != old_b[element.end :]
    ):
        raise RepoPatchError("the patch changed text outside the element's expression")


def elements_of(files: Sequence[tuple[str, str]]) -> list[RepoElement]:
    """(copy-relative path, source) of every page file -> all their elements."""
    return [e for path, source in files for e in parse_page_file(path, source)]
