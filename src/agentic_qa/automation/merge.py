"""Page objects written one test case at a time -> one set for the whole suite. Pure code.

Every worker (agents/write_orchestrator_worker.py) writes its own page objects, so two of them
bring a LoginPage. Pages are the same when they have the same url_path; elements when they
render the same locator; actions when they do the same steps. What is the same is kept once,
under the first name. What only shares a name gets a number (submit -> submit2). The specs
follow every new name.

    merge_drafts([(spec code, its page models), …]) -> ([spec code, …], [page model, …], renamed)
"""

import re
from collections.abc import Container, Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from agentic_qa.automation.pages import render_locator
from agentic_qa.state import ActionStep, PageAction, PageElement, PageModel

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


def _merge_page(into: PageModel, page: PageModel) -> tuple[PageModel, dict[str, str]]:
    """`into` with what `page` adds, and old member -> new member. Raises ValidationError when
    the result would be too large for one page object."""
    elements, actions = list(into.elements), list(into.actions)
    by_locator = {render_locator(e.locator): e.name for e in elements}
    # an element must not take the name of an action of the same page that is still to come
    taken = {e.name for e in elements} | {a.name for a in actions}
    new_names: dict[str, str] = {}
    for element in page.elements:
        locator = render_locator(element.locator)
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


def merge_drafts(drafts: Sequence[Draft]) -> tuple[list[str], list[PageModel], list[str]]:
    """The specs with their new names, the page objects of the suite, and what was renamed
    ("LoginPage.submit->LoginPage.submit2"), in the drafts' order."""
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
                try:
                    merged[at], members = _merge_page(merged[at], page)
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
