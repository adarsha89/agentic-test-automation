"""Phase A (self-healing.md §3.4, D41): which element on the page NOW is the one the test
meant? Code filters and scores; the model is asked only when there is no clear winner, and
then only to pick one of code's top refs. No model call here.

The pool = the ARIA nodes of the page at failure + the elements the discovery probe found
by test id (ARIA snapshots don't show test ids, §4.2).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_qa.analysis.facts import FORM_ROLES, locator_on_page
from agentic_qa.automation.pages import render_locator
from agentic_qa.healing.aria import AriaNode, parse
from agentic_qa.healing.locate import OldElement

TOP = 5  # nodes shown to the model when there is no clear winner
CLEAR_MARGIN = 1.5  # the best must lead the second by this much …
CLEAR_MIN = 4.0  # … and score at least this, with a content signal (name / value / test id)
_CLICKABLE = frozenset(
    {"button", "link", "checkbox", "radio", "tab", "menuitem", "menuitemcheckbox",
     "menuitemradio", "option", "switch", "treeitem"}
)  # fmt: skip
_FILLABLE = frozenset({"textbox", "searchbox", "combobox", "spinbutton"})
_ACTION_ROLES: dict[str, frozenset[str]] = {
    "click": _CLICKABLE,
    "fill": _FILLABLE,
    "selectOption": frozenset({"combobox", "listbox"}),
    "check": frozenset({"checkbox", "radio", "switch"}),
    "uncheck": frozenset({"checkbox", "radio", "switch"}),
}
_TEXT_MATCHERS = frozenset({"toHaveText", "toContainText", "toHaveValue"})
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Discovered:
    """One element the discovery probe found by test id."""

    test_id: str
    text: str = ""
    title: str = ""


@dataclass(frozen=True)
class Target:
    """A node of the new page: an ARIA node, or an element found by test id."""

    ref: str  # n<index> for ARIA nodes, t<index> for test-id elements
    role: str  # "" for a test-id element
    name: str = ""
    text: str = ""
    container: tuple[str, str] | None = None
    path: tuple[tuple[str, str], ...] = ()  # every named ancestor, outermost first
    placeholder: str = ""
    test_id: str = ""
    title: str = ""

    @property
    def label(self) -> str:
        return self.name or self.text

    def describe(self) -> str:
        """One line for the model: what it is and where it sits."""
        what = f"test id {self.test_id!r}" if self.test_id and not self.role else self.role
        parts = [f"{self.ref}: {what}"]
        if self.label:
            parts.append(f'"{self.label}"')
        if self.container:
            parts.append(f'inside {self.container[0]} "{self.container[1]}"')
        return " ".join(parts)


@dataclass(frozen=True)
class Scored:
    target: Target
    score: float
    why: tuple[str, ...]  # the score's parts, for the human
    content: bool  # a name / value / test-id signal, not only role + place


def targets(page_at_failure: str, discovered: Sequence[Discovered]) -> list[Target]:
    out = [
        Target(
            ref=f"n{n.index}",
            role=n.role,
            name=n.name,
            text=n.text,
            container=n.container,
            path=n.path,
            placeholder=n.placeholder,
        )
        for n in parse(page_at_failure)
        if n.role not in {"text", "generic", "strong", "emphasis"} or n.text
    ]
    out += [
        Target(ref=f"t{i}", role="", text=d.text, test_id=d.test_id, title=d.title)
        for i, d in enumerate(discovered)
    ]
    return out


def words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower().replace("_", " ").replace("-", " ")))


def similarity(a: str, b: str) -> float:
    """Token overlap (Jaccard), 0..1: 'Add Coffee Mug to cart' vs '… to basket' = 0.67."""
    wa, wb = words(a), words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def old_nodes(old: OldElement, old_pages: Sequence[str]) -> list[AriaNode]:
    """Where the element sat on the pages the test was written from (D45)."""
    printed = render_locator(old.element.locator, "")
    found: list[AriaNode] = []
    for page in old_pages:
        if locator_on_page(printed, page) is not True:
            continue
        target = old.element.locator.target
        for node in parse(page):
            role_ok = target.role is None or node.role == target.role
            if target.label is not None:
                role_ok = node.role in FORM_ROLES
            if role_ok and target.value and similarity(node.label, target.value) == 1.0:
                found.append(node)
    return found


def _allowed(t: Target, old: OldElement) -> bool:
    """The hard filter by action (§3.4 phase A step 1). Assertions allow any node."""
    if old.op is None or old.op not in _ACTION_ROLES:
        return True
    if not t.role:  # a test-id element: only when the old locator was a test id
        return old.element.locator.target.test_id is not None
    return t.role in _ACTION_ROLES[old.op]


def score(t: Target, old: OldElement, before: Sequence[AriaNode]) -> Scored:
    target = old.element.locator.target
    why: list[str] = []
    total = 0.0
    content = False
    old_role: str | None = target.role or next((n.role for n in before), None)
    if old_role and t.role == old_role:
        total += 3
        why.append("same role +3")
    # Snapshots name containers differently (an MCP snapshot may show `article` without the
    # name error-context.md gives it): the old container anywhere on the new node's path.
    old_container = next((n.container for n in before if n.container), None)
    if old_container and old_container in t.path:
        total += 2
        why.append(f"inside {old_container[1]!r} as before +2")
    if target.value and target.test_id is None and (sim := similarity(t.label, target.value)):
        total += 4 * sim
        content = True
        why.append(f"name overlap +{4 * sim:.1f}")
    if old.expected is not None and old.matcher in _TEXT_MATCHERS:
        if t.label.strip() == old.expected:
            total += 4
            content = True
            why.append(f"shows the asserted {old.expected!r} +4")
        elif len(old.expected) >= 3 and old.expected in t.label:  # "1" is in too much
            total += 1
            why.append(f"contains the asserted {old.expected!r} +1")
    if target.test_id is not None and t.test_id:
        total += 2
        why.append("has a test id +2")
        if sim := similarity(t.test_id, target.test_id):
            total += 2 * sim
            content = True
            why.append(f"test id overlap +{2 * sim:.1f}")
    if old.element.meaning and (sim := similarity(t.label, old.element.meaning)):
        total += sim
        why.append(f"meaning overlap +{sim:.1f}")
    return Scored(target=t, score=round(total, 2), why=tuple(why), content=content)


def rank(
    old: OldElement,
    page_at_failure: str,
    discovered: Sequence[Discovered],
    old_pages: Sequence[str],
) -> list[Scored]:
    before = old_nodes(old, old_pages)
    scored = [
        score(t, old, before) for t in targets(page_at_failure, discovered) if _allowed(t, old)
    ]
    return sorted((s for s in scored if s.score > 0), key=lambda s: -s.score)


def clear_winner(ranked: Sequence[Scored]) -> Target | None:
    """The best, when code needs no model: far enough ahead, with a content signal."""
    if not ranked:
        return None
    best = ranked[0]
    second = ranked[1].score if len(ranked) > 1 else 0.0
    if best.content and best.score >= CLEAR_MIN and best.score - second >= CLEAR_MARGIN:
        return best.target
    return None
