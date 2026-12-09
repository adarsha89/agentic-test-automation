"""Phase B (self-healing.md §3.4) and the choice (§4.3, D43). Code only, no model.

Candidates for ONE chosen element, one per rung of Playwright's preference order where the
page offers the attribute, each also scoped to the element's named container (a refinement
on the same rung, §3.2). The page decides which are unique (the count probe); then:
1. a unique candidate with the OLD strategy, least refined first (smallest change)
2. else the first unique one by rank, then refinement depth
3. nothing unique -> no patch (never nth/first/last)
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from agentic_qa.analysis.facts import FORM_ROLES
from agentic_qa.automation.pages import render_locator
from agentic_qa.healing.match import Discovered, Target
from agentic_qa.state import Locator, LocatorSpec, LocatorStrategy

RANK: dict[LocatorStrategy, int] = {
    "role": 1, "text": 2, "label": 3, "placeholder": 4, "alt_text": 5, "title": 6, "test_id": 7,
}  # fmt: skip
_INTERACTIVE = frozenset(
    {"button", "link", "checkbox", "radio", "tab", "menuitem", "option", "switch",
     "textbox", "searchbox", "combobox", "spinbutton", "slider", "listbox"}
)  # fmt: skip
_SCOPE_ROLES = frozenset({"article", "region", "navigation", "dialog", "form", "listitem", "row"})


@dataclass(frozen=True)
class Candidate:
    spec: LocatorSpec
    refined: bool  # scoped to a container (a refinement on the same rung)

    @property
    def strategy(self) -> LocatorStrategy:
        return self.spec.target.strategy

    @property
    def rendered(self) -> str:
        return render_locator(self.spec, "page")


def _loc(**kwargs: object) -> Locator | None:
    try:
        return Locator.model_validate(kwargs)
    except ValidationError:  # a name too long, a control character: not a candidate
        return None


def _base(t: Target, discovered: Sequence[Discovered]) -> list[Locator]:
    """One locator per rung the element offers, in ladder order (§3.4 phase B table)."""
    out: list[Locator | None] = []
    if t.role and t.name:
        out.append(_loc(role=t.role, name=t.name))
    if t.label and t.role not in _INTERACTIVE:
        out.append(_loc(text=t.label))
    if t.role in FORM_ROLES and t.name:
        out.append(_loc(label=t.name))
    if t.placeholder:
        out.append(_loc(placeholder=t.placeholder))
    if t.role == "img" and t.name:
        out.append(_loc(alt_text=t.name))
    if t.title:
        out.append(_loc(title=t.title))
    if t.test_id:
        out.append(_loc(test_id=t.test_id))
    elif t.label:  # an ARIA node that the discovery probe also found by its test id
        same = [d for d in discovered if d.text and d.text == t.label]
        if len(same) == 1:
            out.append(_loc(test_id=same[0].test_id))
    return [loc for loc in out if loc is not None]


def candidates(t: Target, discovered: Sequence[Discovered]) -> list[Candidate]:
    out: list[Candidate] = []
    scope = (
        _loc(role=t.container[0], name=t.container[1])
        if t.container and t.container[0] in _SCOPE_ROLES
        else None
    )
    for loc in _base(t, discovered):
        out.append(Candidate(LocatorSpec(target=loc), refined=False))
        if scope is not None and loc.test_id is None:
            out.append(Candidate(LocatorSpec(target=loc, within=scope), refined=True))
    seen: set[str] = set()
    unique: list[Candidate] = []
    for c in out:
        if c.rendered not in seen:
            seen.add(c.rendered)
            unique.append(c)
    return unique


def choose(
    found: Sequence[Candidate], counts: Mapping[str, int], old_strategy: LocatorStrategy
) -> Candidate | None:
    """D43: same strategy if unique, else by rank then refinement. Counts by rendered form."""
    unique = [c for c in found if counts.get(c.rendered) == 1]
    same = [c for c in unique if c.strategy == old_strategy]
    pool = same or unique
    return min(pool, key=lambda c: (RANK[c.strategy], c.refined), default=None)
