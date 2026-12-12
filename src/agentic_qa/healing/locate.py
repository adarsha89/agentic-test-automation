"""§4.0: which page-object element broke? Found twice, and both must agree. No model.

- by text: the locator Playwright printed in the error equals render_locator(spec, "") of
  exactly the elements that render to it (D48: every locator was rendered by code)
- by location: the line at error_location names the element: `this.<element>.<op>(` in a
  page object, `<fixture>.<element>` in a spec

Recorded on Playwright 1.65.2 (2026-12-08): error_location is where the locator was USED
(a page-object action line, or a spec assertion line), never the constructor line.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_qa.analysis.facts import printed_locator
from agentic_qa.automation.pages import render_locator
from agentic_qa.state import GeneratedPage, GeneratedScript, PageElement, TestOutcome

_PAGE_USE = re.compile(r"\bthis\.([a-z][A-Za-z0-9]*)\.([a-zA-Z]+)\(")
_SPEC_USE = re.compile(r"\b([a-z][A-Za-z0-9]*Page)\.([a-z][A-Za-z0-9]*)\b")
_MATCHER = re.compile(r"\)\s*(?:\.not)?\.(to[A-Za-z]+)\(\s*(?:'((?:[^'\\]|\\.)*)')?")
_SPEC_OP = re.compile(r"\.([a-z][A-Za-z0-9]*Page)\.([a-z][A-Za-z0-9]*)\.([a-zA-Z]+)\(")


@dataclass(frozen=True)
class OldElement:
    page: GeneratedPage | None  # None: a team-repo page object (healing.repo, D90)
    element: PageElement
    error_locator: str  # as printed: getByRole('button', { name: 'Login', exact: true })
    location: str  # pages/login.page.ts:22
    op: str | None = None  # click, fill, … (an action on the element)
    matcher: str | None = None  # toHaveText, toBeVisible, … (a spec assertion)
    expected: str | None = None  # the matcher's first string argument: '1'
    page_name: str = ""  # the class name when page is None

    @property
    def qualified(self) -> str:
        name = self.page.model.name if self.page is not None else self.page_name
        return f"{name}.{self.element.name}"


class NotFound(LookupError):
    """No single element, or the two ways disagree: no heal, a human looks (§4.0)."""


def _line(code: str, number: int) -> str:
    lines = code.splitlines()
    if not 1 <= number <= len(lines):
        raise NotFound(f"line {number} is not in the file")
    return lines[number - 1]


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def by_text(
    error_locator: str, pages: Sequence[GeneratedPage]
) -> list[tuple[GeneratedPage, PageElement]]:
    return [
        (page, element)
        for page in pages
        for element in page.model.elements
        if render_locator(element.locator, "") == error_locator
    ]


def locate(
    outcome: TestOutcome, scripts: Sequence[GeneratedScript], pages: Sequence[GeneratedPage]
) -> OldElement:
    error_locator = printed_locator(outcome.error)
    if error_locator is None:
        raise NotFound("the error names no locator")
    if not outcome.error_location or ":" not in outcome.error_location:
        raise NotFound("no error location")
    file, _, number = outcome.error_location.rpartition(":")
    if not number.isdigit():
        raise NotFound(f"bad error location {outcome.error_location!r}")
    texts = by_text(error_locator, pages)
    if not texts:
        raise NotFound(f"no page-object element renders to {error_locator}")

    op = matcher = expected = None
    page = next((p for p in pages if p.path == file), None)
    if page is not None:  # an action inside a page object method
        uses = _PAGE_USE.findall(_line(page.code, int(number)))
        if len(uses) != 1:
            raise NotFound(f"{outcome.error_location} names {len(uses)} elements")
        name, op = uses[0]
        hits = [(page, e) for e in page.model.elements if e.name == name]
    else:
        script = next((s for s in scripts if s.path == file), None)
        if script is None:
            raise NotFound(f"{file} is not an approved spec or page object")
        line = _line(script.code, int(number))
        fixtures = {p.model.fixture: p for p in pages}
        hits = [
            (fixtures[fx], e)
            for fx, name in _SPEC_USE.findall(line)
            if fx in fixtures
            for e in fixtures[fx].model.elements
            if e.name == name
        ]
        if m := _MATCHER.search(line):
            matcher, expected = m.group(1), _unescape(m.group(2)) if m.group(2) else None
        if m := _SPEC_OP.search("." + line.strip()):
            op = m.group(3)
        # by-text decides between two elements on one spec line (§4.0 "why both")
        hits = [h for h in hits if h in texts]
    if len(hits) != 1:
        raise NotFound(f"{outcome.error_location} names {len(hits)} matching elements")
    if hits[0] not in texts:
        raise NotFound(
            f"the error's locator {error_locator} is not the element at {outcome.error_location}"
        )
    found_page, element = hits[0]
    return OldElement(
        page=found_page,
        element=element,
        error_locator=error_locator,
        location=outcome.error_location,
        op=op,
        matcher=matcher,
        expected=expected,
    )
