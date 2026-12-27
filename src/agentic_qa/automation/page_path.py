"""Do the steps of a drafted test case lead from page to page as the app does?

A small model walks the right way through the app, then leaves a page change out of the steps it
writes down (SHOP-15, 2026-12-24: 'Click the "Remove Baseball Cap" button', which is on /cart,
while the test was on /checkout). Pure code: it follows the steps through the pages and clicks
exploring saw. Whatever it can't tell (a click exploring never did, an element it never saw)
makes the page unknown, and nothing is reported until the page is known again.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import get_args
from urllib.parse import urlsplit

from agentic_qa.automation.locators import CONTROL_ROLES
from agentic_qa.automation.pages import snapshot_elements, snapshot_path
from agentic_qa.automation.steps import proven_steps, ran_code
from agentic_qa.state import AriaRole, ToolCall

_LINK = re.compile(
    r"""^(?P<indent>\s*)- '?link "(?P<name>(?:[^"\\]|\\.)*)".*:\n"""
    r"(?P=indent)  - /url: (?P<url>\S+)",
    re.MULTILINE,
)
# proven_steps: "/cart: getByTestId('checkout-link').click() (then on /checkout)"
_ACTION = re.compile(r"^(?P<page>/\S*): (?P<code>.+?)(?: \(then on (?P<then>\S+)\))?$")
_LOCATOR_NAME = re.compile(r"(?:name: |getBy(?!Role)\w+\()'((?:[^'\\]|\\.)*)'")
_QUOTED = re.compile(r"[\"“`']([^\"“”`']+)[\"”`']")
# `the heading with role "heading" and accessible name "Your cart"`: the kind, not a text
_QUOTED_ROLE = re.compile(rf"\brole [\"“`']({'|'.join(get_args(AriaRole))})[\"”`']", re.IGNORECASE)
_URL = re.compile(r"https?://[^\s\"'`),]+|(?<![\w/.])/[\w\-./]*")
_OPEN = re.compile(r"^(open|navigate|go|visit|return|load|browse)\b", re.IGNORECASE)
_CLICK = re.compile(r"^(click|press|tap|submit|choose|follow)\b", re.IGNORECASE)
_FIELD = re.compile(
    r"^(fill|type|enter|input|select|check(?! that)|uncheck|clear)\b", re.IGNORECASE
)
_LOOK = re.compile(
    r"^(verify|confirm|ensure|assert|check that|leave|wait|observe)\b", re.IGNORECASE
)
_WHERE = re.compile(r"^(?:on|in|from|at) [^,]+, ", re.IGNORECASE)  # "On the cart page, click ..."

# What a snapshot shows that is no control: `- heading "Your cart" [level=1]`, `- text: Total`,
# `- alert [ref=e3]: "Error: x"`. Playwright quotes the whole key when a name has a colon:
# `- 'heading "Checkout: your information" [level=1]'`
_SHOWN_LINE = re.compile(
    r"""^\s*- (?P<quote>')?(?P<role>[a-z]+)(?: "(?P<name>(?:[^"\\]|\\.)*)")?(?: \[[^\]]*\])*"""
    r"""(?(quote)'):?(?: (?P<text>\S.*?))?\s*$""",
    re.MULTILINE,
)
_PAGE_TITLE = re.compile(r"^- Page Title: (.+?)\s*$", re.MULTILINE)
# A snapshot can't prove that something is missing
_ABSENT = re.compile(
    r"\b(?:not|no|never|without|hidden|gone|absent|disappears?|removed)\b|n't\b", re.IGNORECASE
)


_COUNT = re.compile(r"(?<=\S)\s*\(?\d+\)?$")  # "Cart 1", "Inbox (3)": a badge

# What a page showed after a click on it that did not leave it: (path, name) -> its controls
After = Mapping[tuple[str, str], set[str]]


def _path(url: str) -> str:
    return urlsplit(url).path.rstrip("/.") or "/"


def _plain(name: str) -> str:
    """Without a count at the end: "Cart" is "Cart 1" once a product is in it."""
    return _COUNT.sub("", name)


def _key(name: str) -> str:
    """Normalize names the same way for captured controls and verified locators."""
    return " ".join(name.split()).casefold()


def controls(snapshot: str) -> set[str] | None:
    """The names of what a user can act on; None when the snapshot was cut off."""
    if not snapshot.rstrip().endswith("```"):
        return None
    return {_plain(n) for role, n in snapshot_elements(snapshot) if role in CONTROL_ROLES and n}


def acted_on(result: str) -> str | None:
    """The name in the locator a browser call ran. The last one: containers come first."""
    names = _LOCATOR_NAME.findall(ran_code(result))
    return _plain(names[-1]) if names else None


@dataclass
class SeenApp:
    """What exploring one scenario showed: the controls of each page and where clicks led."""

    controls: dict[str, set[str]] = field(default_factory=dict)  # path -> names
    shown: dict[str, set[str]] = field(default_factory=dict)  # the same, without test ids
    leads_to: dict[tuple[str, str], set[str]] = field(default_factory=dict)  # (path, name)
    partial: set[str] = field(default_factory=set)  # only seen with the snapshot cut off

    def pages_with(self, name: str) -> set[str]:
        return {page for page, names in self.controls.items() if name in names}


def seen_app(snapshots: Sequence[str], calls: Sequence[ToolCall]) -> SeenApp:
    app = SeenApp()
    whole: set[str] = set()
    for text in snapshots:
        page = snapshot_path(text)
        if page is None:
            continue
        (whole if text.rstrip().endswith("```") else app.partial).add(page)
        named = {_plain(n) for r, n in snapshot_elements(text) if r in CONTROL_ROLES and n}
        app.controls.setdefault(page, set()).update(named)
        app.shown.setdefault(page, set()).update(named)
        for link in _LINK.finditer(text):
            if link["url"].startswith("/"):  # another site, or "#": where it leads is unknown
                app.leads_to.setdefault((page, _plain(link["name"])), set()).add(_path(link["url"]))
    app.partial -= whole
    for step in proven_steps(calls):
        if not (action := _ACTION.match(step)) or "goto(" in action["code"]:
            continue
        page = _path(action["page"])
        # the last name: "within" containers come first
        if not (names := _LOCATOR_NAME.findall(action["code"])):
            continue
        name = _plain(names[-1])
        app.controls.setdefault(page, set()).add(name)
        if action["code"].endswith(".click()"):
            then = _path(action["then"]) if action["then"] else page
            app.leads_to.setdefault((page, name), set()).add(then)
    return app


def _named(step: str, app: SeenApp, *, field_step: bool) -> str | None:
    """The control a step acts on: a quoted name, or for a field also one named in words (what
    is quoted there is often the value). None: none that exploring saw, or more than one."""
    known = {n for names in app.controls.values() for n in names}
    quoted = _LOCATOR_NAME.findall(step) or _QUOTED.findall(step)
    found = {_plain(q) for q in quoted} & known
    if not found and field_step:
        found = {n for n in known if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", step)}
        found = {n for n in found if not any(n != o and n in o for o in found)}
    return found.pop() if len(found) == 1 else None


_KIND = (
    r"(?:text ?box|text ?field|field|input|button|link|check ?box|radio(?: button)?|"
    r"combo ?box|drop-?down|select|tab|menu item|switch|slider)"
)
_KEEPS_VALUE = re.compile(r"\b(?:contains?|value|retains?|keeps?|still|shows?)\b", re.IGNORECASE)
_MESSAGE = re.compile(r"\b(?:error|alert|message|text|heading|warning)\b", re.IGNORECASE)


_ADD = re.compile(r"^(add|remove|delete)\b", re.IGNORECASE)  # "Add the Baseball Cap to the cart"
_TO_PAGE = re.compile(
    r"\b(?:to|open|visit|load|browse) (?:the )?(?P<name>[\w -]+?) page\b", re.IGNORECASE
)


_POINTS_TO = re.compile(r"\b(?:href|(?:points?|leads?|links?) (?:back )?to)\b", re.IGNORECASE)


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.casefold()) if w not in ("the", "a", "an")]


def _next_to_kind(words: str, app: SeenApp) -> str | None:
    """The one seen control named next to its kind: "First Name textbox", "the link Cancel"."""
    known = {n for names in app.controls.values() for n in names if n}
    found = {
        n
        for n in known
        if re.search(rf"(?<!\w){re.escape(n)} {_KIND}\b", words, re.IGNORECASE)
        or re.search(rf"\b{_KIND} {re.escape(n)}(?!\w)", words, re.IGNORECASE)
    }
    found = {n for n in found if not any(n != o and n in o for o in found)}
    return found.pop() if len(found) == 1 else None


def _acted_name(step: str, app: SeenApp, *, add: bool) -> str | None:
    """The control an action names in other words than the page does, still one that was seen:
    "Fill in the first name field", "Add the Baseball Cap to the cart" (the button is "Add
    Baseball Cap to cart"). For add / remove every word of the control must be in the step."""
    if name := _next_to_kind(_QUOTED.split(step, maxsplit=1)[0], app):
        return name
    if not add:
        return None
    said = set(_words(step))
    known = {n for names in app.controls.values() for n in names if n}
    verb = _words(step)[0]
    found = {n for n in known if _words(n)[:1] == [verb] and set(_words(n)) <= said}
    return found.pop() if len(found) == 1 else None


def _page_named(step: str, captured: set[str]) -> set[str]:
    """ "Navigate to the cart page" -> {/cart}, when a page of that name was captured."""
    if not (to := _TO_PAGE.search(step)):
        return set()
    name = _words(to["name"])
    return {p for p in captured if name and _words(p) == name}


def _looked_at(step: str, app: SeenApp) -> str | None:
    """The control a check names without quotes: "Verify that the First Name textbox is visible"
    (SHOP-15, 2026-12-26: refused, so the whole run stopped). Only next to its kind, so "the
    Cart page" is not the Cart link. What a check quotes must have been seen itself, unless it is
    the value of the control named before it."""
    words = _QUOTED.split(step, maxsplit=1)[0]
    if words != step and (_MESSAGE.search(words) or not _KEEPS_VALUE.search(words)):
        return None
    return _next_to_kind(words, app)


def _unquoted(text: str) -> str:
    """A YAML value as the page shows it: "Error: x" and 'It''s' without their quotes."""
    if len(text) > 1 and text[0] == text[-1] == '"':
        try:
            return str(json.loads(text))
        except ValueError:
            return text
    if len(text) > 1 and text[0] == text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


def shown_texts(snapshot: str) -> set[tuple[str, str]]:
    """(role, text) of what a page shows besides its controls, and ("title", the page title).
    Controls stay out: they need a locator that worked, and a field's text is what was typed."""
    head, _, body = snapshot.partition("### Snapshot")
    found = {("title", title) for title in _PAGE_TITLE.findall(head)}
    for line in _SHOWN_LINE.finditer(body):
        if line["role"] in CONTROL_ROLES:
            continue
        if line["name"]:
            name = line["name"].replace("''", "'") if line["quote"] else line["name"]
            found.add((line["role"], _unquoted(f'"{name}"')))
        if line["text"]:
            found.add((line["role"], _unquoted(line["text"])))
    return {(role, " ".join(text.split())) for role, text in found}


def _is_shown(step: str, shown: set[tuple[str, str]]) -> bool:
    """Does a snapshot prove this check? Every text it quotes must be there, whole and in the
    same case, as the kind of element the step names."""
    step = _QUOTED_ROLE.sub(r"role \1", step)
    quoted = {" ".join(q.split()) for q in _QUOTED.findall(step)}
    words = _QUOTED.sub(" ", step)
    if not quoted or _ABSENT.search(words):
        return False
    kinds = ("title", "heading", "alert")
    kind = next((k for k in kinds if re.search(rf"\b{k}\b", words, re.IGNORECASE)), "")
    texts = {text for role, text in shown if (role == kind if kind else role != "title")}
    return quoted <= texts


def wrong_pages(
    steps: Sequence[str],
    snapshots: Sequence[str],
    calls: Sequence[ToolCall],
    after: After | None = None,
) -> list[str]:
    """One line per step that uses a control of a page the test is not on, or one that an
    earlier step made disappear (after: an empty cart has no "Checkout")."""
    after = after or {}
    app = seen_app(snapshots, calls)
    problems: list[str] = []
    here: set[str] = set()  # the pages the test can be on; empty: unknown
    now: set[str] | None = None  # what the page shows, when the last click changed it in place
    for number, written in enumerate(steps, start=1):
        step = _WHERE.sub("", written.strip())
        urls = {_path(u) for u in _URL.findall(step)}
        # some models write the Playwright code next to the words
        click = ".click()" in step or bool(_CLICK.match(step))
        if _OPEN.match(step) and not click:
            here, now = (urls if len(urls) == 1 else set()), None
            continue
        if _LOOK.match(step):
            # An address it checks may be a page that exploring reached in another way
            here |= urls
            continue
        if not click and not _FIELD.match(step):
            here, now = set(), None  # not one of the steps this knows, it may lead anywhere
            continue
        name = _named(step, app, field_step=not click)
        if name is None:
            if click:
                here, now = set(), None
            continue
        having = app.pages_with(name)
        if here and not here & having and here <= app.controls.keys() - app.partial:
            problems.append(
                f'Step {number} uses "{name}", which is on {" or ".join(sorted(having))}, but '
                f"after the steps before it the test is on {' or '.join(sorted(here))}."
            )
        elif now is not None and name not in now and any(name in app.shown[p] for p in here):
            problems.append(
                f'Step {number} uses "{name}", which {" or ".join(sorted(here))} does not show any '
                "more after the steps before it."
            )
        here = here & having or having
        if click:
            now = None
            if len(here) == 1 and (key := (next(iter(here)), name)) in after:
                now = after[key]
            outcomes = [app.leads_to.get((page, name)) for page in here]
            here = {p for o in outcomes if o for p in o} if all(outcomes) else set()
    return problems


@dataclass(frozen=True)
class CoverageGap:
    """A drafted step without evidence for its page or its successfully verified locator."""

    number: int
    step: str
    reason: str
    # A "Verify ..." step whose target nothing captured matches. There are endless ways to word a
    # check ("the cart count shows 1"), so it is reported, and does not stop the run (2026-12-26)
    check: bool = False

    def describe(self) -> str:
        return f"Step {self.number}: {self.step} — {self.reason}"


def step_identity(
    step: str, snapshots: Sequence[str], calls: Sequence[ToolCall]
) -> tuple[str, str] | None:
    """Stable action/check identity, so a re-draft cannot evade a gap by dropping the step."""
    app = seen_app(snapshots, calls)
    text = _WHERE.sub("", step.strip())
    add = bool(_ADD.match(text))
    click = ".click()" in text or bool(_CLICK.match(text)) or add
    field = bool(_FIELD.match(text))
    look = bool(_LOOK.match(text))
    if not (click or field or look):
        return None
    name = _named(text, app, field_step=field or click)
    if name is None and look:
        urls = {_path(url) for url in _URL.findall(text)}
        quoted = [_plain(q) for q in _QUOTED.findall(text) if _path(q) not in urls]
        if len(quoted) == 1:
            name = quoted[0]
    if name is None and look:
        name = _looked_at(text, app)
    if name is None and (click or field):
        name = _acted_name(text, app, add=add)
    if name is None:
        return ("raw", " ".join(text.casefold().split()))
    return ("click" if click else "field" if field else "check", _plain(_key(name)))


def step_coverage_gaps(
    steps: Sequence[str],
    snapshots: Sequence[str],
    calls: Sequence[ToolCall],
    verified_locators: Mapping[str, set[str]],
    *,
    start_url: str | None = None,
) -> list[CoverageGap]:
    """Require each browser step to point to a captured page and verified locator.

    ``verified_locators`` is built only when PageStoreMiddleware has successfully run a
    browser action or visibility check. Page opening and URL checks need a captured page;
    control/text actions also need the matching verified locator on that page.
    """
    app = seen_app(snapshots, calls)
    captured = {_path(path) for snapshot in snapshots if (path := snapshot_path(snapshot))}
    verified: dict[str, set[str]] = {}
    for page, names in verified_locators.items():
        verified.setdefault(_path(page), set()).update(_plain(_key(name)) for name in names)
    by_name: dict[str, set[str]] = {}
    for page, names in verified.items():
        for known in names:
            if known:
                by_name.setdefault(known, set()).add(page)

    shown: dict[str, set[tuple[str, str]]] = {}
    for snapshot in snapshots:
        if path := snapshot_path(snapshot):
            shown.setdefault(_path(path), set()).update(shown_texts(snapshot))

    gaps: list[CoverageGap] = []
    here: set[str] = set()
    for number, written in enumerate(steps, start=1):
        step = _WHERE.sub("", written.strip())
        urls = {_path(url) for url in _URL.findall(step)}
        add = bool(_ADD.match(step))
        click = ".click()" in step or bool(_CLICK.match(step)) or add
        field = bool(_FIELD.match(step))
        look = bool(_LOOK.match(step))

        if _OPEN.match(step) and not click:
            if not urls:
                urls = _page_named(step, captured)
            if not urls and number == 1 and start_url:
                urls = {_path(start_url)}
            if len(urls) != 1:
                gaps.append(CoverageGap(number, written, "the destination page is not identified"))
                here = set()
            else:
                destination = next(iter(urls))
                if destination not in captured:
                    gaps.append(
                        CoverageGap(number, written, f"page {destination} has no captured snapshot")
                    )
                here = {destination}
            continue

        if look and _POINTS_TO.search(step):
            urls = set()  # where a link leads, not where the test is
        if look and urls:
            missing = urls - captured
            if missing:
                gaps.append(
                    CoverageGap(
                        number,
                        written,
                        "no captured snapshot for " + ", ".join(sorted(missing)),
                    )
                )
            here |= urls

        if click or field or look:
            name = _named(step, app, field_step=field or click)
            quoted = {_plain(_key(q)) for q in _QUOTED.findall(step) if _path(q) not in urls}
            if name is None and look:
                candidates = quoted & by_name.keys()
                if len(candidates) == 1:
                    name = next(iter(candidates))
            if name is None and look:
                name = _looked_at(step, app)
            if name is None and (click or field):
                name = _acted_name(step, app, add=add)
            if name is None:
                # one page must show all of it; where the test is unknown, any page may
                if look and any(_is_shown(step, shown.get(p, set())) for p in here or captured):
                    continue
                if click or field or (look and (not urls or quoted)):
                    gaps.append(
                        CoverageGap(
                            number,
                            written,
                            "the target cannot be matched to one captured control or verified text",
                            check=look and not (click or field),
                        )
                    )
                continue

            candidates = by_name.get(_plain(_key(name)), set()) & captured
            available = candidates & here if here else candidates
            if not available:
                page_hint = (
                    "; verified on " + ", ".join(sorted(candidates))
                    if candidates
                    else "; no successful locator verification is recorded"
                )
                reason = (
                    f'"{name}" has no successfully verified locator on the captured page'
                    f" required by this step{page_hint}"
                )
                if here and candidates and (click or field):
                    # The locator is fine, the way to its page is not in the steps (SC-2 of
                    # SHOP-15, 2026-12-27: told to verify it again, the model did only that)
                    reason = (
                        f"a step is missing before this one: the test is still on "
                        f'{" or ".join(sorted(here))}, but "{name}" is on another page'
                        f"{page_hint}"
                    )
                gaps.append(
                    CoverageGap(number, written, reason, check=look and not (click or field))
                )

            having = app.pages_with(name)
            if not having:
                having = candidates
            here = here & having or having
            if click:
                outcomes = [app.leads_to.get((page, name)) for page in here]
                here = (
                    {page for outcome in outcomes if outcome for page in outcome}
                    if outcomes and all(outcomes)
                    else set()
                )
            continue

        if look:
            continue
        if step:
            gaps.append(
                CoverageGap(number, written, "the step is not a recognized page or element action")
            )
        here = set()
    return gaps


def _clicked_on(calls: Sequence[ToolCall]) -> list[str]:
    """How the model named what it clicked: the code may only have its test id."""
    names = []
    for call in calls:
        if call.name == "browser_click":
            try:
                names.append(str(json.loads(call.args).get("element") or ""))
            except (ValueError, AttributeError):  # args are cut off when they are long
                continue
    return names


def first_guess(
    steps: Sequence[str], snapshots: Sequence[str], calls: Sequence[ToolCall]
) -> int | None:
    """For exploring that ended early: the index of the first step nobody saw the app do. It
    names a page that was never open, or clicks something that was never clicked and is no link
    to a page that was seen. None: no such step. A name exploring never saw is not judged."""
    app = seen_app(snapshots, calls)
    clicked = _clicked_on(calls)
    for index, written in enumerate(steps):
        if {_path(u) for u in _URL.findall(written)} - app.controls.keys() - {"/"}:
            return index
        step = _WHERE.sub("", written.strip())
        if not (".click()" in step or _CLICK.match(step)):
            continue
        name = _named(step, app, field_step=False)
        if name is None or any(name in c for c in clicked):
            continue
        leads = {p for (_, n), pages in app.leads_to.items() if n == name for p in pages}
        if not leads & app.controls.keys():
            return index
    return None
