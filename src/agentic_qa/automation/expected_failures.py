"""Tests that fail because of a filed bug, marked with Playwright's test.fail() (D116).

    mark(code, {"SC-3": "KAN-50"})   # adds one line at the top of SC-3's test
    marks(code)                      # the marks a file has, to check files a model wrote

A marked test still runs. While the bug is there it counts as passed; once the app is fixed it
is reported ("expected to fail, but passed"), so the mark is removed then. Only code marks
tests, after a person approved them: the bytes that ran before (D30) had no mark."""

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from agentic_qa.automation_repo.chunking import _parser

_SCENARIO = re.compile(r"\s*(SC-\d+)\b")
_TEST = frozenset({"test", "it"})


def reason(scenario_id: str, key: str) -> str:
    return f"Known bug {key} ({scenario_id}): fails until the app is fixed"


def mark_line(scenario_id: str, key: str) -> str:
    return f"test.fail(true, '{reason(scenario_id, key)}');"


@dataclass(frozen=True)
class Marks:
    first: Counter[str]  # reasons of the marks that are the first statement of a test
    all: Counter[str]  # every test.fail(...), wherever it is


def mark(code: str, bugs: Mapping[str, str]) -> str:
    """The code with a mark in the test of each scenario; its title starts with the id."""
    src = code.encode("utf-8")
    edits: list[tuple[int, str]] = []
    for call in _calls(_parser().parse(src).root_node):
        body = _test_body(call, src)
        if body is None:
            continue
        found = _SCENARIO.match(_string(_args(call)[0], src))
        if found and (key := bugs.get(found.group(1))):
            line = src[: call.start_byte].rsplit(b"\n", 1)[-1]
            indent = re.match(rb"[ \t]*", line)
            pad = (indent.group().decode() if indent else "") + "  "
            edits.append((body.start_byte + 1, f"\n{pad}{mark_line(found.group(1), key)}"))
    for at, text in sorted(edits, reverse=True):
        src = src[:at] + text.encode("utf-8") + src[at:]
    return src.decode("utf-8")


def marks(code: str) -> Marks:
    src = code.encode("utf-8")
    first: Counter[str] = Counter()
    every: Counter[str] = Counter()
    for call in _calls(_parser().parse(src).root_node):
        if _name(call, src) in {f"{t}.fail" for t in _TEST}:
            args = _args(call)
            every[_string(args[-1], src) if args else ""] += 1
        body = _test_body(call, src)
        statements = [n for n in body.named_children if n.type != "comment"] if body else []
        if not statements or statements[0].type != "expression_statement":
            continue
        inner = statements[0].named_children[0]
        if inner.type == "call_expression" and _name(inner, src) in {f"{t}.fail" for t in _TEST}:
            args = _args(inner)
            # without `true` it may be a condition that never holds
            if len(args) == 2 and args[0].type == "true":
                first[_string(args[1], src)] += 1
    return Marks(first, every)


def mark_problems(old: str, new: str, bugs: Mapping[str, str]) -> tuple[set[str], list[str]]:
    """(scenarios this file marks right, what is wrong) for a file a model wrote."""
    before, after = marks(old), marks(new)
    wanted = {reason(i, key): i for i, key in bugs.items()}
    added_first, added = after.first - before.first, after.all - before.all
    done = {i for text, i in wanted.items() if added_first[text] == 1 and added[text] == 1}
    wrong = [text for text in added if wanted.get(text) not in done]
    return done, [
        f"test.fail({text!r}) must be copied as it is in <generated_spec>, once, as the first "
        "line of the same test; add no other test.fail"
        for text in wrong
    ]


def _calls(root: Node) -> list[Node]:
    out, stack = [], [root]
    while stack:
        node = stack.pop()
        if node.type == "call_expression":
            out.append(node)
        stack.extend(reversed(node.named_children))
    return out


def _args(call: Node) -> list[Node]:
    args = call.child_by_field_name("arguments")
    return [n for n in args.named_children if n.type != "comment"] if args else []


def _name(call: Node, src: bytes) -> str:
    function = call.child_by_field_name("function")
    return src[function.start_byte : function.end_byte].decode("utf-8") if function else ""


def _string(node: Node, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8").strip("'\"`")


def _test_body(call: Node, src: bytes) -> Node | None:
    """The { ... } of test('title', [details,] async (...) => { ... })."""
    args = _args(call)
    if _name(call, src) not in _TEST or len(args) < 2:
        return None
    body = args[-1].child_by_field_name("body")
    return body if body is not None and body.type == "statement_block" else None
