"""Page objects: PageModel (data, from the model) -> TypeScript (code, from here only). D48.

Pure functions, no I/O. Two promises the rest of the system relies on:

1. `render_locator(spec, receiver="")` is EXACTLY how Playwright prints that locator in an
   error ("Locator: …" / "waiting for …"; recorded on Playwright 1.65.2, 2026-12-08). Step 9
   matches a failure to a page element with it (self-healing.md §4.0).
2. `render_page` puts one element per constructor line and one action step per line, so a
   healed locator is a one-line diff and an error location names one element.
"""

import difflib
import json
import re
from collections.abc import Iterable, Sequence
from urllib.parse import urlsplit

from agentic_qa.state import ActionStep, GeneratedPage, Locator, LocatorSpec, PageModel

HEADER = "// Generated from pages.json by agentic_qa.automation.pages. Do not edit by hand.\n"
_METHOD = {
    "role": "getByRole",
    "text": "getByText",
    "label": "getByLabel",
    "placeholder": "getByPlaceholder",
    "alt_text": "getByAltText",
    "title": "getByTitle",
    "test_id": "getByTestId",
}
_OP = {
    "click": "click",
    "fill": "fill",
    "check": "check",
    "uncheck": "uncheck",
    "select_option": "selectOption",
    "press": "press",
}


def ts_string(text: str) -> str:
    """A single-quoted TS string literal, escaped as Playwright prints it: \\ and '.
    Control characters can't reach here (LocatorText forbids them); refuse them anyway."""
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in text):
        raise ValueError(f"control character in {text!r}")
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _call(loc: Locator, receiver: str) -> str:
    prefix = f"{receiver}." if receiver else ""
    method = _METHOD[loc.strategy]
    if loc.role is not None:
        options = []
        if loc.name is not None:
            options.append(f"name: {ts_string(loc.name)}")
            if loc.exact:
                options.append("exact: true")
        opts = f", {{ {', '.join(options)} }}" if options else ""
        return f"{prefix}{method}({ts_string(loc.role)}{opts})"
    value = loc.value or ""
    if loc.test_id is not None:
        return f"{prefix}{method}({ts_string(value)})"
    exact = ", { exact: true }" if loc.exact else ""
    return f"{prefix}{method}({ts_string(value)}{exact})"


def render_locator(spec: LocatorSpec, receiver: str = "page") -> str:
    """LocatorSpec -> TS expression. receiver="" gives Playwright's printed form."""
    parts: list[str] = []
    if spec.within is not None:
        parts.append(_call(spec.within, receiver))
        if spec.within_has_text is not None:
            parts.append(f".filter({{ hasText: {ts_string(spec.within_has_text)} }})")
        if spec.within_has is not None:
            parts.append(f".filter({{ has: {_call(spec.within_has, receiver)} }})")
        parts.append("." + _call(spec.target, ""))
    else:
        parts.append(_call(spec.target, receiver))
    if spec.has_text is not None:
        parts.append(f".filter({{ hasText: {ts_string(spec.has_text)} }})")
    return "".join(parts)


def _step_arg(step: ActionStep) -> str:
    """What the call gets: the parameter, a fixed option as a string literal (D96), or
    nothing."""
    if step.option is not None:
        return ts_string(step.option)
    return step.arg or ""


def render_page(model: PageModel) -> str:
    fields = "".join(f"  readonly {e.name}: Locator;\n" for e in model.elements)
    assigns = "".join(
        f"    this.{e.name} = {render_locator(e.locator, 'page')};\n" for e in model.elements
    )
    methods = [
        "  async goto(): Promise<void> {\n"
        f"    await this.page.goto({ts_string(model.url_path)});\n"
        "  }\n"
    ]
    for action in model.actions:
        params = ", ".join(f"{p}: string" for p in action.params)
        body = "".join(
            f"    await this.{s.element}.{_OP[s.op]}({_step_arg(s)});\n" for s in action.steps
        )
        methods.append(f"  async {action.name}({params}): Promise<void> {{\n{body}  }}\n")
    return (
        f"{HEADER}"
        "import type { Locator, Page } from '@playwright/test';\n\n"
        f"export class {model.name} {{\n"
        f"{fields}\n"
        "  constructor(readonly page: Page) {\n"
        f"{assigns}"
        "  }\n\n" + "\n".join(methods) + "}\n"
    )


def render_fixtures(pages: Sequence[PageModel], e2e_fixtures: str) -> str:
    """The run's fixtures.ts: the Step 1 fixtures plus one fixture per page object (D49).
    `e2e_fixtures` is the relative import path of e2e/fixtures, computed by the writer."""
    source = ts_string(e2e_fixtures)
    if not pages:  # no page objects: the plain re-export (Step 6 before the revision)
        return f"export {{ expect, test }} from {source};\n"
    ordered = sorted(pages, key=lambda p: p.name)
    imports = "".join(
        f"import {{ {p.name} }} from {ts_string('./' + p.path.removesuffix('.ts'))};\n"
        for p in ordered
    )
    types = "; ".join(f"{p.fixture}: {p.name}" for p in ordered)
    fixtures = "".join(
        f"  {p.fixture}: async ({{ page }}, use) => {{\n    await use(new {p.name}(page));\n  }},\n"
        for p in ordered
    )
    return (
        "// Generated by agentic_qa.automation.writer. Do not edit by hand.\n"
        f"import {{ test as base }} from {source};\n"
        f"{imports}\n"
        f"export const test = base.extend<{{ {types} }}>({{\n"
        f"{fixtures}"
        "});\n"
        f"export {{ expect }} from {source};\n"
    )


def pages_json(pages: Iterable[PageModel]) -> str:
    """pages.json: the page models of a run, the source of truth for Step 9."""
    return json.dumps([p.model_dump(mode="json") for p in pages], indent=2) + "\n"


# ---- checks on the model's page data (code, before anything is written) --------------------


# Roles a getByLabel / getByPlaceholder locator finds: form controls.
_FORM_ROLES = frozenset(
    {"textbox", "searchbox", "combobox", "checkbox", "radio", "spinbutton", "slider", "switch"}
)
MAX_SUGGESTIONS = 5
# snapshot lines: `- button "Login" [ref=e10]` (role + name) and `- text: Username`. Playwright
# puts the whole key in quotes when the name has a colon, and doubles a ' in it:
# `- 'heading "Checkout: your information" [level=1]'`
_NAMED_LINE = re.compile(r"""^\s*- (')?([a-z]+) "((?:[^"\\]|\\.)*)\"""", re.MULTILINE)
_TEXT_LINE = re.compile(r"^\s*- text: (.+?)\s*$", re.MULTILINE)
_URL_LINE = re.compile(r"^- Page URL: (\S+)", re.MULTILINE)


def locator_texts(spec: LocatorSpec) -> list[tuple[str, frozenset[str] | None]]:
    """Every user-visible string of a locator, with the roles it may be the name of (None:
    any). That's what must be on a page the agent saw. Test ids are not in ARIA snapshots,
    so they can't be checked here (Step 7 will)."""
    out: list[tuple[str, frozenset[str] | None]] = []
    for loc in (spec.target, spec.within, spec.within_has):
        if loc is None or not loc.value or loc.test_id is not None:
            continue
        if loc.role is not None:
            out.append((loc.value, frozenset({loc.role})))
        elif loc.label is not None or loc.placeholder is not None:
            out.append((loc.value, _FORM_ROLES))
        else:
            out.append((loc.value, None))
    out += [(t, None) for t in (spec.within_has_text, spec.has_text) if t]
    return out


def snapshot_path(snapshot: str) -> str | None:
    """'- Page URL: http://host/login' (or '/login', origin already removed) -> '/login'."""
    found = _URL_LINE.search(snapshot)
    return (urlsplit(found.group(1)).path.rstrip("/") or "/") if found else None


def snapshot_elements(snapshot: str) -> list[tuple[str, str]]:
    """(role, name) of every named element a snapshot shows; `- text:` lines as role text."""
    named = [
        (role, name.replace("''", "'") if quoted else name)
        for quoted, role, name in _NAMED_LINE.findall(snapshot)
    ]
    return named + [("text", m.group(1)) for m in _TEXT_LINE.finditer(snapshot)]


def suggest(text: str, roles: frozenset[str] | None, snapshot: str) -> list[str]:
    """What the page shows instead of `text`, as snapshot lines (button "Login"): the
    closest names of the same kind of element, else every name of that kind, else the
    closest names of any kind. Code picks the candidates; the model picks among them.
    `snapshot` may be several snapshots of one page, newest first: candidates keep that
    order (the newest state first), not difflib's score order."""
    elements = list(dict.fromkeys(snapshot_elements(snapshot)))  # unique, in page order
    same = [e for e in elements if roles is None or e[0] in roles]

    def shown(found: Sequence[tuple[str, str]]) -> list[str]:
        return [f'{role} "{name}"' for role, name in found[:MAX_SUGGESTIONS]]

    def closest(pool: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        names = difflib.get_close_matches(text, [n for _, n in pool], MAX_SUGGESTIONS, 0.5)
        return [e for e in pool if e[1] in names]

    if near := closest(same):
        return shown(list(dict.fromkeys(near)))
    if same and roles is not None:
        return shown(same)
    return shown(list(dict.fromkeys(closest(elements))))


def ungrounded(
    pages: Sequence[PageModel], snapshots: Sequence[str]
) -> list[tuple[PageModel, str, str, frozenset[str] | None]]:
    """(page, element name, text, roles) for every string no snapshot shows."""
    seen = "\n".join(snapshots)
    return [
        (page, element.name, text, roles)
        for page in pages
        for element in page.elements
        for text, roles in locator_texts(element.locator)
        if text not in seen
    ]


def _hint(
    page: PageModel, text: str, roles: frozenset[str] | None, snaps: dict[str, list[str]]
) -> str:
    own = snaps.get(page.url_path.rstrip("/") or "/")
    if not own:  # nothing to choose from: say so, never invite another guess
        return (
            f"; you saw no snapshot of {page.url_path}, so use only elements from the pages you saw"
        )
    if options := suggest(text, roles, "\n".join(own)):
        return f"; on {page.url_path} the page shows: {', '.join(options)}"
    return ""


def page_problems(pages: Sequence[PageModel], snapshots: Sequence[str]) -> list[str]:
    """Problems the model can fix: duplicate pages, strings no snapshot shows. For a missing
    string, the page's own snapshots say what is there instead (check, then choose again).

    `snapshots`: EVERY snapshot exploration took, newest first, not only the ones the write
    prompt got. One URL has several states: SHOP-17 (2026-12-10) clicked "Add Baseball Cap to
    cart", so the newest /inventory snapshot showed "Remove ..." and the right name failed."""
    problems: list[str] = []
    names = [p.name for p in pages]
    paths = [p.path for p in pages]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"page objects listed twice: {', '.join(dupes)}")
    elif dupes := sorted({p for p in paths if paths.count(p) > 1}):
        problems.append(f"page objects with the same file: {', '.join(dupes)}")
    snaps: dict[str, list[str]] = {}  # path -> its snapshots, newest first
    for snap in snapshots:
        if (path := snapshot_path(snap)) is not None:
            snaps.setdefault(path, []).append(snap)
    for page, element, text, roles in ungrounded(pages, snapshots):
        problems.append(
            f"{page.name}.{element}: {text!r} is not on any page you saw; copy names exactly "
            f"from the snapshots{_hint(page, text, roles, snaps)}"
        )
    problems += option_problems(pages, snapshots, snaps)
    return problems


def snapshot_options(snapshot: str) -> list[str]:
    """Every option label a snapshot lists (`- option "Price (low to high)"`), in order."""
    return [name for role, name in snapshot_elements(snapshot) if role == "option"]


def option_problems(
    pages: Sequence[PageModel], snapshots: Sequence[str], snaps: dict[str, list[str]]
) -> list[str]:
    """D96: a fixed select_option option must be one the page listed, like an element's name.
    The hint lists the options the page's own snapshots show."""
    seen = {o for snap in snapshots for o in snapshot_options(snap)}
    problems: list[str] = []
    for page in pages:
        own = snaps.get(page.url_path.rstrip("/") or "/", [])
        listed = list(dict.fromkeys(o for snap in own for o in snapshot_options(snap)))
        for action in page.actions:
            for step in action.steps:
                if step.option is None or step.option in seen:
                    continue
                hint = (
                    f"; on {page.url_path} the page lists: "
                    + ", ".join(f"option {o!r}" for o in listed)
                    if listed
                    else f"; no snapshot of {page.url_path} lists any option"
                )
                problems.append(
                    f"{page.name}.{action.name}: option {step.option!r} is not on any page you "
                    f"saw; copy the label exactly from the snapshot{hint}"
                )
    return problems


# ---- pruning: only what the specs use becomes code -------------------------------------------


def prune_unused(
    pages: Sequence[PageModel], codes: Sequence[str]
) -> tuple[list[PageModel], list[str]]:
    """Drop the page objects, actions and elements no spec uses, before they are checked:
    an element the flow doesn't need can't fail the run, and isn't written as code.

    Used = `<fixture>.<member>` in a spec (loginPage.login, productsPage.heading), plus the
    elements a used action steps through. A page whose fixture no spec names is dropped.
    A page that would be left with no element (only goto() used) is kept whole: a page
    object needs one. A use this misses is not silent: tsc in the gate fails on it.
    Returns the pages to keep and what was dropped ('LoginPage.heading', 'CartPage')."""
    code = "\n".join(codes)
    kept: list[PageModel] = []
    dropped: list[str] = []
    for page in pages:
        if not re.search(rf"\b{page.fixture}\b", code):
            dropped.append(page.name)
            continue
        used = set(re.findall(rf"\b{page.fixture}\s*\.\s*([A-Za-z_]\w*)", code))
        actions = tuple(a for a in page.actions if a.name in used)
        used |= {s.element for a in actions for s in a.steps}
        elements = tuple(e for e in page.elements if e.name in used)
        if not elements:
            kept.append(page)
            continue
        dropped += [f"{page.name}.{a.name}" for a in page.actions if a not in actions]
        dropped += [f"{page.name}.{e.name}" for e in page.elements if e not in elements]
        kept.append(page.model_copy(update={"elements": elements, "actions": actions}))
    return kept, dropped


def to_generated(pages: Sequence[PageModel]) -> list[GeneratedPage]:
    return [GeneratedPage(path=p.path, model=p, code=render_page(p)) for p in pages]
