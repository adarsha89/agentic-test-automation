"""Page objects written one test case at a time -> one set for the whole suite. Pure code.

Every worker (agents/write_orchestrator_worker.py) writes its own page objects, so two of them
bring a LoginPage. Pages are the same when they have the same url_path; elements when they
render the same locator, or one that differs only in `exact` and finds the same element in every
snapshot; actions when they do the same steps. What is the same is kept once, under the first
name. What only shares a name gets a number (submit -> submit2). The specs follow every new name.

    merge_drafts([(spec code, its page models), …], snapshots)
        -> ([spec code, …], [page model, …], renamed)
"""

import re
from collections.abc import Container, Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from agentic_qa.automation.pages import render_locator, snapshot_elements, snapshot_path
from agentic_qa.state import ActionStep, LocatorSpec, PageAction, PageElement, PageModel

MAX_NAME = 40  # state.Member and PageModel.name

Draft = tuple[str, Sequence[PageModel]]


@dataclass
class _Names:
    """How one spec must now call one of its page objects."""

    fixture: str
    members: dict[str, str] = field(default_factory=dict)  # old member -> new member


def _free(name: str, taken: Container[str], suffix: str = "") -> str:
    """login -> login, login2, login3 …; LoginPage (suffix "Page") -> Login2Page."""
    if name not in taken:
        return name
    stem = name.removesuffix(suffix) if suffix else name
    n = 2
    while (candidate := f"{stem[: MAX_NAME - 3]}{n}{suffix}") in taken:
        n += 1
    return candidate


def _path(page: PageModel) -> str:
    return page.url_path.rstrip("/") or "/"


def _body(action: PageAction) -> tuple[object, ...]:
    """What an action does, whatever its parameters are called: calls pass them in order."""
    order = {p: i for i, p in enumerate(action.params)}
    steps = tuple(
        (s.element, s.op, None if s.arg is None else order[s.arg], s.option) for s in action.steps
    )
    return (len(action.params), steps)


def _loose(spec: LocatorSpec) -> str:
    """The locator without its `exact`."""
    target = spec.target.model_copy(update={"exact": False})
    return render_locator(spec.model_copy(update={"target": target}))


def _finds(spec: LocatorSpec, snapshot: str) -> list[tuple[str, str]]:
    role, name = spec.target.role, spec.target.name or ""
    return [
        (r, n)
        for r, n in snapshot_elements(snapshot)
        if r == role and (n == name if spec.target.exact else name.casefold() in n.casefold())
    ]


def _same_element(a: LocatorSpec, b: LocatorSpec, shown: Sequence[str]) -> bool:
    """Only `exact` differs, and in every snapshot of the page both find the same one element.
    SHOP-15 (2026-12-27): one test had it and the others not, so the suite got checkoutLink2,
    login2, … "Cart" stays two: with a product in it the link is "Cart 1", not exactly "Cart"."""
    if a.target.role is None or not a.target.name or _loose(a) != _loose(b):
        return False
    if not all(s.rstrip().endswith("```") for s in shown):
        return False  # cut off: a second match may be further down
    found = [(_finds(a, s), _finds(b, s)) for s in shown]
    return any(x for x, _ in found) and all(x == y and len(x) <= 1 for x, y in found)


def _merge_page(
    into: PageModel, page: PageModel, shown: Sequence[str] = ()
) -> tuple[PageModel, dict[str, str]]:
    """`into` with what `page` adds, and old member -> new member. shown: the snapshots of this
    page. Raises ValidationError when the result would be too large for one page object."""
    elements, actions = list(into.elements), list(into.actions)
    by_locator = {render_locator(e.locator): e.name for e in elements}
    # an element must not take the name of an action of the same page that is still to come
    taken = {e.name for e in elements} | {a.name for a in actions}
    new_names: dict[str, str] = {}
    for element in page.elements:
        locator = render_locator(element.locator)
        if locator not in by_locator:
            twin = next(
                (e.name for e in elements if _same_element(e.locator, element.locator, shown)), None
            )
            if twin is not None:
                by_locator[locator] = twin
        if locator not in by_locator:
            name = _free(element.name, taken | set(new_names.values()))
            by_locator[locator] = name
            taken.add(name)
            elements.append(element.model_copy(update={"name": name}))
        new_names[element.name] = by_locator[locator]
    by_body = {_body(a): a.name for a in actions}
    for action in page.actions:
        steps = tuple(s.model_copy(update={"element": new_names[s.element]}) for s in action.steps)
        moved = action.model_copy(update={"steps": steps})
        body = _body(moved)
        if body not in by_body:
            name = _free(action.name, taken)
            by_body[body] = name
            taken.add(name)
            actions.append(moved.model_copy(update={"name": name}))
        new_names[action.name] = by_body[body]
    # validated again: the limits on a page object's size, and that every name is unique
    merged = PageModel(
        name=into.name,
        url_path=into.url_path,
        elements=tuple(PageElement.model_validate(e.model_dump()) for e in elements),
        actions=tuple(
            PageAction(
                name=a.name,
                params=a.params,
                steps=tuple(ActionStep.model_validate(s.model_dump()) for s in a.steps),
            )
            for a in actions
        ),
    )
    return merged, new_names


def _rename(code: str, names: dict[str, _Names]) -> str:
    """All names in one pass, so a new name is never renamed again."""
    if not names:
        return code
    fixtures = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    used = re.compile(rf"(?<![\w$.])({fixtures})\b(?:(\s*\.\s*)([A-Za-z_]\w*))?")

    def new(match: re.Match[str]) -> str:
        to = names[match[1]]
        if match[2] is None:
            return to.fixture
        return f"{to.fixture}{match[2]}{to.members.get(match[3], match[3])}"

    return used.sub(new, code)


def merge_drafts(
    drafts: Sequence[Draft], snapshots: Sequence[str] = ()
) -> tuple[list[str], list[PageModel], list[str]]:
    """The specs with their new names, the page objects of the suite, and what was renamed
    ("LoginPage.submit->LoginPage.submit2"), in the drafts' order. snapshots: what exploring
    saw; without them only locators written the same way are the same element."""
    merged: list[PageModel] = []
    codes: list[str] = []
    renamed: list[str] = []
    for code, pages in drafts:
        names: dict[str, _Names] = {}
        joined: set[int] = set()  # two pages of ONE draft are never the same fixture
        for page in pages:
            members: dict[str, str] = {}
            at = next(
                (i for i, m in enumerate(merged) if i not in joined and _path(m) == _path(page)),
                None,
            )
            if at is not None:
                shown = [s for s in snapshots if snapshot_path(s) == _path(page)]
                try:
                    merged[at], members = _merge_page(merged[at], page, shown)
                except ValidationError:  # too large together: a page object of its own
                    at = None
            if at is None:
                at = len(merged)
                name = _free(page.name, {m.name for m in merged}, "Page")
                merged.append(page.model_copy(update={"name": name}))
            joined.add(at)
            now = merged[at]
            names[page.fixture] = _Names(now.fixture, members)
            if now.name != page.name:
                renamed.append(f"{page.name}->{now.name}")
            renamed += [
                f"{now.name}.{old}->{now.name}.{new}" for old, new in members.items() if old != new
            ]
        codes.append(_rename(code, names))
    return codes, merged, renamed
