"""What exploring did in the app and the drafted test case does not say (D120).

page_path.py asks whether every written step was really done. This asks the opposite: a small
model walks the right way through the app and then writes the steps from memory, without "Add
Coffee Mug to cart", so the test opens an empty cart (SHOP-15, 2026-12-26, twice). Pure code: it
compares the recorded browser actions with the steps.

Only actions that change something count: filling in a field, choosing an option, and clicks on
anything but a link. Links and opened pages are ways to get somewhere, and another way is fine.
An action after the last one the test case uses is no part of the way to it.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_qa.state import ToolCall

_CHANGES = frozenset(
    {"browser_click", "browser_type", "browser_fill_form", "browser_select_option"}
)
_ROLE = re.compile(
    r"getByRole\('(?P<role>\w+)'(?:, \{ name: '(?P<name>(?:[^'\\]|\\.)*)'[^}]*\})?\)"
)
_LABEL = re.compile(r"getBy(?:Label|Placeholder|Text|Title|AltText)\('((?:[^'\\]|\\.)*)'")
_LOOK = re.compile(r"^(verify|confirm|ensure|assert|check that|wait|observe)\b", re.IGNORECASE)
_KIND = re.compile(
    r"\s+(?:button|link|field|input|text ?box|check ?box|drop-?down|combo ?box|tab|icon)$",
    re.IGNORECASE,
)
_COUNT = re.compile(r"(?<=\S)\s*\(?\d+\)?$")  # "Cart 1": a badge
_SMALL = frozenset({"the", "a", "an", "to", "your", "of", "in", "into"})


@dataclass(frozen=True)
class _Done:
    names: tuple[str, ...]  # how the page and the model name the control
    changes: bool


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold())) - _SMALL


def _said_name(call: ToolCall) -> str:
    """How the model named what it acted on: the code may only have a test id."""
    try:
        said = str(json.loads(call.args).get("element") or "")
    except (ValueError, AttributeError):
        return ""
    return _KIND.sub("", said.strip())


def _done(calls: Sequence[ToolCall]) -> list[_Done]:
    """The actions that worked, in order. A failed or blocked one has no code."""
    out = []
    for call in calls:
        if call.name not in _CHANGES:
            continue
        said = _said_name(call)
        for line in call.code.splitlines():
            if not line.startswith("await page."):
                continue
            roles = [*_ROLE.finditer(line)]  # the last: containers come first
            role = roles[-1] if roles else None
            label = _LABEL.findall(line)
            shown = (role["name"] if role else "") or (label[-1] if label else "")
            names = tuple(dict.fromkeys(_COUNT.sub("", n) for n in (shown, said) if n))
            link = role is not None and role["role"] == "link"
            # a click on a test id: the code can't tell a link from a button
            unknown = role is None and call.name == "browser_click"
            if names:
                out.append(_Done(names, changes=not (link or unknown)))
    return out


def left_out(steps: Sequence[str], calls: Sequence[ToolCall]) -> list[str]:
    """One sentence for each action the way to the end of the test case had and its steps don't."""
    acting = [_words(s) for s in steps if not _LOOK.match(s.strip())]

    def written(done: _Done) -> bool:
        return any(_words(name) <= step for name in done.names for step in acting)

    done = _done(calls)
    used = [i for i, d in enumerate(done) if written(d)]
    missing: dict[str, str] = {}
    for i, d in enumerate(done[: used[-1]] if used else []):
        if d.changes and not written(d):
            after = done[next(u for u in used if u > i)].names[0]
            missing[d.names[0]] = f'"{d.names[0]}" was used before "{after}"'
    return list(missing.values())
