"""A flat test (`page.getByRole(...)`) -> the same test on page objects. Pure code, no model.

    to_page_objects(code, seen)      which page each locator is on, one element per locator, and
                                     the spec with `loginPage.loginButton` in place of the locator
    runs(code, pages)                neighbouring actions on one page: what a method could hold
    with_methods(code, pages, …)     those statements as one call: loginPage.login(user, password)
    to_flat(code, pages)             the way back, for a test that a reviewer sent back

The rewrite never changes what a test does: an element holds exactly the locator the test had, and
every page object wraps the same `page`. A locator put on the wrong page object is untidy, not
broken. So a page that can't be told is a guess here, never an error.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import ValidationError
from tree_sitter import Node

from agentic_qa.automation.page_path import SeenApp, _plain
from agentic_qa.automation.pages import (
    locator_texts,
    render_locator,
    snapshot_elements,
    snapshot_path,
    suggest,
    ts_string,
)
from agentic_qa.automation_repo.chunking import _parser
from agentic_qa.automation_repo.locators import Unsupported, parse_locator, to_spec
from agentic_qa.state import (
    RESERVED_MEMBERS,
    ActionStep,
    LocatorSpec,
    PageAction,
    PageElement,
    PageModel,
)

Edit = tuple[int, int, str]  # byte range -> the text in its place (one line)
Op = Literal["click", "fill", "check", "uncheck", "select_option", "press"]

MAX_NAME = 40  # state.Member
_GET_BY = re.compile(r"getBy[A-Z]\w*")
# They narrow or combine a locator in ways the page objects' data can't hold
_NOT_MODELLED = frozenset(
    {"first", "last", "nth", "locator", "frameLocator", "contentFrame", "and", "or", "all"}
)
_SUFFIX = {
    "button": "Button", "link": "Link", "textbox": "Field", "searchbox": "Field",
    "spinbutton": "Field", "combobox": "Select", "listbox": "Select", "checkbox": "Checkbox",
    "radio": "Radio", "switch": "Switch", "heading": "Heading", "alert": "Alert", "img": "Image",
}  # fmt: skip
_OPS: dict[str, tuple[Op, int]] = {  # Playwright's method -> (ours, how many arguments)
    "click": ("click", 0),
    "fill": ("fill", 1),
    "check": ("check", 0),
    "uncheck": ("uncheck", 0),
    "selectOption": ("select_option", 1),
    "press": ("press", 1),
}
_METHOD = {ours: theirs for theirs, (ours, _) in _OPS.items()}
_CALLBACK = re.compile(r"\basync\s*\(\s*\{([^}]*)\}\s*\)\s*=>")
_UNSAFE_PARAMS = frozenset(
    (  # noqa: SIM905
        "break case catch class const continue debugger default delete do else enum export "
        "extends false finally for function if import in instanceof new null return super switch "
        "this throw true try typeof var void while with yield let static await async page"
    ).split(" ")
)


@dataclass(frozen=True)
class Seen:
    """What exploring showed: the snapshots (newest first, relative URLs), where clicks led, and
    the locators that worked (page path -> locators as Playwright prints them). expected: the
    plan and the test case, whose texts a test may check although no page showed them."""

    snapshots: Sequence[str] = ()
    app: SeenApp = field(default_factory=SeenApp)
    worked: Mapping[str, Sequence[str]] = field(default_factory=dict)
    expected: str = ""

    def paths(self) -> list[str]:
        """In the order the pages were first visited."""
        found = [snapshot_path(s) for s in reversed(self.snapshots)]
        return list(dict.fromkeys(p for p in found if p))


@dataclass(frozen=True)
class Converted:
    code: str
    pages: tuple[PageModel, ...] = ()
    problems: tuple[tuple[int, str], ...] = ()  # (line of the flat test, what is wrong)
    lines: tuple[int, ...] = ()  # line n of `code` was line lines[n - 1] of the flat test

    def flat_line(self, line: int) -> int:
        return self.lines[line - 1] if 0 < line <= len(self.lines) else line


# ---- reading TypeScript --------------------------------------------------------------------


def _text(node: Node, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8")


def _walk(node: Node, *, tokens: bool = False) -> Iterator[Node]:
    """Every node, in the order of the source. tokens: brackets and the like too."""
    stack = [node]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children if tokens else node.named_children))


def _chain(node: Node, src: bytes) -> tuple[Node, list[tuple[str, Node | None, Node]]]:
    """page.getByRole('x').click() -> (page, [(getByRole, args, node), (click, args, node)]).
    A property without a call has no args."""
    links: list[tuple[str, Node | None, Node]] = []
    while True:
        member, args = node, None
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is None or function.type != "member_expression":
                break
            member, args = function, node.child_by_field_name("arguments")
        if member.type != "member_expression":
            break
        prop, inner = member.child_by_field_name("property"), member.child_by_field_name("object")
        if prop is None or inner is None:
            break
        links.append((_text(prop, src), args, node))
        node = inner
    return node, links[::-1]


def _literal(node: Node | None, src: bytes) -> str | None:
    """What a string literal says; None for anything else."""
    if node is None or node.type != "string":
        return None
    return re.sub(r"\\(.)", r"\1", _text(node, src)[1:-1])


def _apply(src: bytes, edits: Sequence[Edit]) -> tuple[str, tuple[int, ...]]:
    """The new source, and for each of its lines the line it was."""
    out: list[bytes] = []
    lines, at, line = [1], 0, 1
    for start, end, text in sorted(edits):
        kept = src[at:start]
        for _ in range(kept.count(b"\n")):
            line += 1
            lines.append(line)
        line += src[start:end].count(b"\n")
        out += [kept, text.encode("utf-8")]
        at = end
    for _ in range(src[at:].count(b"\n")):
        line += 1
        lines.append(line)
    return b"".join([*out, src[at:]]).decode("utf-8"), tuple(lines)


# ---- names ---------------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.replace("'", ""))


def _camel(words: Sequence[str], room: int = MAX_NAME) -> str:
    """Whole words, as many as fit: ["Add", "to", "cart"] -> addToCart."""
    out = ""
    for word in words:
        part = word[0].upper() + (word[1:].lower() if word.isupper() else word[1:])
        if len(out) + len(part) > room:
            break
        out += part
    return out[:1].lower() + out[1:]


def _free(name: str, taken: set[str], suffix: str = "") -> str:
    stem, n, found = name.removesuffix(suffix) if suffix else name, 2, name
    while found in taken:
        found = f"{stem[: MAX_NAME - 3]}{n}{suffix}"
        n += 1
    return found


def element_name(spec: LocatorSpec, taken: set[str]) -> str:
    """getByRole('button', { name: 'Login' }) -> loginButton. The same locator gets the same name
    in every test, so the tests of a suite share it (automation/merge.py)."""
    target = spec.target
    if target.role is not None:
        suffix = _SUFFIX.get(target.role, target.role[0].upper() + target.role[1:])
        words = _words(target.name or "")
    else:
        suffix = {
            "label": "Field",
            "placeholder": "Field",
            "text": "Text",
            "alt_text": "Image",
        }.get(target.strategy, "")
        words = _words(target.value or "")
    for text in (
        spec.has_text,
        spec.within_has_text,
        spec.within_has.value if spec.within_has else None,
        spec.within.value if spec.within else None,
    ):
        words += _words(text or "")
    stem = _camel(words, MAX_NAME - len(suffix) - 2)
    if suffix and stem.lower().endswith(suffix.lower()):
        suffix = ""
    name = stem + suffix if stem else suffix[:1].lower() + suffix[1:]
    if not re.match(r"[a-z]", name):  # "$9.99" -> 999Text; "购物车" -> ""
        name = f"item{name[:1].upper()}{name[1:]}"
    return _free(name, taken | RESERVED_MEMBERS)


def page_name(path: str) -> str:
    """/checkout/overview -> CheckoutOverviewPage; /product/7 -> ProductPage; / -> HomePage."""
    words = [w for part in path.split("/") for w in _words(part) if not w.isdigit()]
    stem = _camel(words, MAX_NAME - 6) or "home"
    if not stem[0].isalpha():
        stem = f"at{stem}"
    stem = stem[0].upper() + stem[1:]
    return stem if stem.endswith("Page") and stem != "Page" else f"{stem}Page"


# ---- which page a locator is on ------------------------------------------------------------


def _key(locator: str) -> str:
    """Playwright's generator leaves `exact` out; the test may have it."""
    return locator.replace(", { exact: true }", "").replace(", exact: true", "")


def _shows(snapshot: str, spec: LocatorSpec) -> bool:
    """Whether a snapshot has what the locator names, as the same kind of element."""
    elements = snapshot_elements(snapshot)
    texts = locator_texts(spec)
    for text, roles in texts:
        if roles is None:
            if text not in snapshot:
                return False
        elif not any(r in roles and text.casefold() in n.casefold() for r, n in elements):
            return False
    if not texts:
        role = spec.target.role
        return (
            role is not None and re.search(rf"^\s*- {role}\b", snapshot, re.MULTILINE) is not None
        )
    return True


def _pages_with(spec: LocatorSpec, seen: Seen) -> list[str]:
    printed = _key(render_locator(spec, ""))
    showing = {snapshot_path(s) for s in seen.snapshots if _shows(s, spec)}
    worked = {p for p, locators in seen.worked.items() if printed in {_key(x) for x in locators}}
    order = [*seen.paths(), *sorted(worked)]
    return list(dict.fromkeys(p for p in order if p in showing or p in worked))


def _checked(expr: Node, src: bytes) -> bool:
    """Whether the locator is what an expect(...) looks at."""
    call = expr.parent.parent if expr.parent is not None else None
    function = call.child_by_field_name("function") if call is not None else None
    return function is not None and _text(function, src) in ("expect", "expect.soft")


def _alert_is_named(spec: LocatorSpec, name: str, seen: Seen) -> bool:
    """Whether exploring showed that this alert really has a name (the app gave it a label):
    a snapshot has `alert "name"`, or the locator worked. `alert: text` is only its text."""
    if any(("alert", name) in snapshot_elements(s) for s in seen.snapshots):
        return True
    printed = _key(render_locator(spec, ""))
    return any(printed == _key(x) for locators in seen.worked.values() for x in locators)


def _not_seen(spec: LocatorSpec, seen: Seen, here: str | None, *, checked: bool) -> str | None:
    """Why a locator can't be right: it names something no page showed. None: it may be.

    checked: a text that the plan expects is fine then. Exploring may have missed the error
    message, and if the app never shows it, the test has to fail (SHOP-15, 2026-12-25).
    An alert's text is not its name: getByRole('alert', { name }) matched nothing although a
    snapshot had the text (SHOP-15 SC-4, 2026-12-27)."""
    everything = "\n".join(seen.snapshots)
    for text, roles in locator_texts(spec):
        planned = checked and text in seen.expected
        known = planned or text in everything
        if known and roles == frozenset({"alert"}) and not _alert_is_named(spec, text, seen):
            return (
                "an alert has no accessible name, so this finds nothing: find it by role alone "
                "and check its text: "
                f"await expect(page.getByRole('alert')).toHaveText({ts_string(text)})"
            )
        if text in everything or (planned and roles is None):
            continue
        if planned:
            quoted = ts_string(text)
            return (
                f"no page you saw has {text!r} as the name of a {spec.target.role or 'field'}; "
                f"check it as a text: await expect(page.getByText({quoted})).toBeVisible()"
            )
        own = "\n".join(s for s in seen.snapshots if here and snapshot_path(s) == here)
        shown = suggest(text, roles, own or everything)
        where = f"On {here} the" if own else "The"
        return f"{text!r} is not on any page you saw; copy names exactly from the pages" + (
            f". {where} page shows: {', '.join(shown)}" if shown else ""
        )
    return None


def _path_of(url: str) -> str | None:
    if not url.startswith("/"):
        return None
    return urlsplit(url).path.rstrip("/") or "/"


def _expected_path(args: Node | None, src: bytes, known: Sequence[str]) -> str | None:
    """toHaveURL('/cart') or toHaveURL(/cart$/) -> /cart; None when it can't be told."""
    if args is None or not args.named_children:
        return None
    first = args.named_children[0]
    if (url := _literal(first, src)) is not None:
        return _path_of(url)
    pattern = first.child_by_field_name("pattern") if first.type == "regex" else None
    if pattern is None:
        return None
    try:
        found = [p for p in known if re.search(_text(pattern, src).replace(r"\/", "/"), p)]
    except re.error:
        return None
    return min(found, key=len) if found else None  # /checkout/ also fits /checkout/overview


# ---- flat -> page objects ------------------------------------------------------------------


@dataclass
class _Draft:
    """A page object while the test is read."""

    name: str
    url_path: str
    elements: dict[str, PageElement] = field(default_factory=dict)  # printed locator -> element

    @property
    def fixture(self) -> str:
        return self.name[0].lower() + self.name[1:]

    def member(self, spec: LocatorSpec) -> str:
        printed = render_locator(spec, "")
        if printed not in self.elements:
            name = element_name(spec, {e.name for e in self.elements.values()})
            self.elements[printed] = PageElement(name=name, locator=spec)
        return self.elements[printed].name


@dataclass
class _Reader:
    src: bytes
    seen: Seen
    drafts: dict[str, _Draft] = field(default_factory=dict)  # url_path -> page object
    edits: list[Edit] = field(default_factory=list)
    opened: list[tuple[Node, str]] = field(default_factory=list)  # page.goto('/x') calls
    problems: list[tuple[int, str]] = field(default_factory=list)
    here: str | None = None  # the page the test is on, as far as code can tell
    # The last page something proved: opened, its address checked, or an element of it used. A
    # click only suggests the next one: with an error message the test is still on this one.
    proved: str | None = None
    clicked: bool = False  # since then
    sure: bool = False  # code knows `here`: proved, or the last click leads to one page only

    def problem(self, node: Node, text: str) -> None:
        self.problems.append((node.start_point.row + 1, text))

    def prove(self, path: str | None) -> None:
        if path:
            self.here, self.proved, self.clicked, self.sure = path, path, False, True

    def draft(self, path: str) -> _Draft:
        # a page object's path has letters, digits, _ and - only: /cart.html is kept as /cart,
        # and its goto() is then never used
        url_path = cast(re.Match[str], re.match(r"/[A-Za-z0-9/_-]*", path))[0].rstrip("/") or "/"
        if url_path not in self.drafts:
            used = {d.name for d in self.drafts.values()}
            words = set(re.findall(r"\w+", self.src.decode("utf-8")))
            used |= {w[0].upper() + w[1:] for w in words if w.endswith("Page")}
            self.drafts[url_path] = _Draft(_free(page_name(url_path), used, "Page"), url_path)
        return self.drafts[url_path]

    def not_here(self, spec: LocatorSpec, having: Sequence[str]) -> str | None:
        """Why the test can't use this element yet: exploring saw it on other pages only, and
        code knows the test is not on one of them. SHOP-15 SC-4 (2026-12-27) looked for the
        cart's "Checkout" on /inventory: nothing in the test opened the cart."""
        app = self.seen.app
        if (
            not self.sure
            or not having
            or spec.target.test_id is not None  # snapshots show no test ids
            or self.here not in app.controls.keys() - app.partial
            or {self.here, self.proved} & set(having)
        ):
            return None
        return (
            f"this is on {' or '.join(having)}, but the test is still on {self.here}: first go "
            f"there, for example with await page.goto({ts_string(having[0])})"
        )

    def locator(self, expr: Node, then: str | None) -> None:
        """One whole locator of the test: put it on its page."""
        try:
            _, spec = to_spec(expr, self.src)
        except Unsupported as exc:
            self.problem(
                expr,
                f"{_text(expr, self.src)[:120]}: {exc}. Use getBy... with the text itself in "
                "quotes, and narrow it with a getBy... container or .filter({ hasText })",
            )
            return
        if why := _not_seen(spec, self.seen, self.here, checked=_checked(expr, self.src)):
            self.problem(expr, why)
            return
        having = _pages_with(spec, self.seen)
        if why := self.not_here(spec, having):
            self.problem(expr, why)  # and read on from the right page: one mistake, one problem
        if not having:  # only the plan has it, such as an error message
            self.here = self.proved or self.here
        elif self.here not in having and (
            spec.target.test_id is None or self.clicked or not self.here
        ):
            # (snapshots show no test ids: one that worked on another page may be on this one too)
            self.here = having[0]
        self.prove(self.here)
        path = self.here or next(iter(self.seen.paths()), "/")
        draft = self.draft(path)
        member = draft.member(spec)
        self.edits.append((expr.start_byte, expr.end_byte, f"{draft.fixture}.{member}"))
        if then == "click":  # to the page it leads to, when exploring saw one
            named = [t for t in (spec.target.value or spec.target.test_id,) if t]
            leads = {
                p
                for name in named
                for (page, control), pages in self.seen.app.leads_to.items()
                if page == path and control == _plain(name)
                for p in pages
            }
            self.sure = len(leads) == 1
            if self.sure:
                self.here = leads.pop()
            self.clicked = True

    def read(self, root: Node) -> None:
        stack = [root]
        while stack:
            node = stack.pop()
            base, links = _chain(node, self.src)
            if not links:
                stack.extend(reversed(node.named_children))
                continue
            stack.extend(reversed(self.expression(base, links)))

    def expression(self, base: Node, links: list[tuple[str, Node | None, Node]]) -> list[Node]:
        """One `a.b(…).c(…)`; returns what is still to be read inside it."""
        rest = [args for _, args, _ in links if args is not None]
        names = [name for name, _, _ in links]
        building = next((i for i, n in enumerate(names) if _GET_BY.fullmatch(n)), None)
        raw = next((i for i, n in enumerate(names) if n in ("locator", "frameLocator")), None)
        if building is None and raw is None:
            if names[:1] == ["goto"] and _text(base, self.src) == "page":
                self.goto(links[0])
            if names[-1] == "toHaveURL":
                self.prove(_expected_path(links[-1][1], self.src, self.seen.paths()))
            return [base, *rest]
        node = links[-1][2]
        if raw is not None and (building is None or raw < building):
            self.problem(node, f"{names[raw]}() is not allowed: find the element with getBy...")
            return []
        if _text(base, self.src) != "page" or building != 0:
            self.problem(
                node,
                f"{_text(node, self.src)[:120]}: start every locator at page, as one expression: "
                "page.getByRole('dialog').getByRole('button', { name: 'Close' })",
            )
            return []
        end = 1
        while end < len(names) and (_GET_BY.fullmatch(names[end]) or names[end] == "filter"):
            end += 1
        then = names[end] if end < len(names) else None
        if then in _NOT_MODELLED:
            self.problem(
                node,
                f".{then}() is not allowed: name the one element you mean, or narrow it with a "
                "getBy... container or .filter({ hasText })",
            )
            return []
        self.locator(links[end - 1][2], then)
        return [args for _, args, _ in links[end:] if args is not None]

    def goto(self, link: tuple[str, Node | None, Node]) -> None:
        _, args, node = link
        given = args.named_children if args is not None else []
        url = _literal(given[0], self.src) if given else None
        if url is None:
            return
        self.prove(_path_of(url))
        if len(given) == 1:
            self.opened.append((node, url))


def _fixture_edit(src: bytes, fixtures: Sequence[str], drop: Sequence[str] = ()) -> list[Edit]:
    """The test's parameter list: page, the page objects, then what it had."""
    code = src.decode("utf-8")
    found = _CALLBACK.search(code)
    if found is None:
        return []
    had = [p.strip() for p in found[1].split(",") if p.strip()]
    names = list(dict.fromkeys(["page", *fixtures, *(h for h in had if h not in drop)]))
    start = len(code[: found.start(1)].encode("utf-8"))
    return [(start, start + len(found[1].encode("utf-8")), f" {', '.join(names)} ")]


def to_page_objects(code: str, seen: Seen) -> Converted:
    """problems: the test is then left as it was, for the model to correct."""
    src = code.encode("utf-8")
    root = _parser().parse(src).root_node
    if root.has_error:
        # the smallest one: the parser may also mark the whole file
        broken = [n for n in _walk(root, tokens=True) if n.type == "ERROR" or n.is_missing]
        bad = min(broken, key=lambda n: n.end_byte - n.start_byte, default=root)
        return Converted(
            code, problems=((bad.start_point.row + 1, "this is not valid TypeScript"),)
        )
    if _CALLBACK.search(code) is None:
        why = "write the test as test('...', { tag: '...' }, async ({ page }) => { ... })"
        return Converted(code, problems=((1, why),))
    reader = _Reader(src, seen)
    reader.read(root)
    problems, edits = list(reader.problems), list(reader.edits)
    drafts = [d for d in reader.drafts.values() if d.elements]
    if not drafts and not problems:
        problems.append((1, "the test uses no element of the app: check what the page shows"))
    pages: list[PageModel] = []
    for d in drafts:
        try:
            pages.append(
                PageModel(name=d.name, url_path=d.url_path, elements=tuple(d.elements.values()))
            )
        except ValidationError as exc:  # more elements than a page object may have
            problems.append((1, f"{d.name}: {exc.errors()[0]['msg']}"))
    if problems:
        return Converted(code, problems=tuple(dict.fromkeys(problems)))
    by_path = {p.url_path: p for p in pages}
    edits += [
        (node.start_byte, node.end_byte, f"{by_path[url].fixture}.goto()")
        for node, url in reader.opened
        if url in by_path  # exactly: goto() opens url_path, nothing else
    ]
    edits += _fixture_edit(src, [p.fixture for p in pages])
    new, lines = _apply(src, edits)
    return Converted(new, tuple(pages), (), lines)


_ADDRESS = re.compile(r"/[a-z]|\b(?:url|page|address|redirect\w*|screen)\b", re.IGNORECASE)


_CHECK_STEP = re.compile(r"^(?:verify|confirm|ensure|assert|check that)\b", re.IGNORECASE)


def _names_address(texts: Sequence[str], path: str) -> bool:
    """path as the test has it: '/cart', or a pattern such as /\\/cart$/."""
    plain = path[1:-1] if path.startswith("/") and "\\/" in path else path
    plain = re.sub(r"[\\^$]", "", plain)
    if not re.search(r"/\w", plain):
        return False
    whole = re.compile(rf"{re.escape(plain)}(?![\w/-])")
    return any(whole.search(text) for text in texts)


def added_ending(
    code: str, steps: Sequence[str], expected: Sequence[str], asked: Sequence[str] = ()
) -> tuple[int, str] | None:
    """(line, why) of an address check after the last step, which the test case does not have.
    SHOP-15 SC-2 ended on an error message; two tests then checked for /inventory, where the
    app never goes, one although the prompt forbids it. Only the ending, and only when the last
    step does not speak of a page: a check in between may be a step in other words.
    Not added: an address among the checks the test case ends with (the last may be another one),
    or in what the reviewer asked for (`asked`). SHOP-15, 2026-12-26: "check that the URL is
    /cart" was refused five times, and the run failed."""
    if not steps or _ADDRESS.search(steps[-1]):
        return None
    src = code.encode("utf-8")
    checks = [
        (node, path)
        for node in _walk(_parser().parse(src).root_node)
        if node.type == "expression_statement" and (path := _address_checked(node, src))
    ]
    if not checks:
        return None
    last, path = checks[-1]
    acting = [i for i, s in enumerate(steps) if not _CHECK_STEP.match(s.strip())]
    closing = steps[acting[-1] + 1 :] if acting else steps
    if _names_address([*closing, *asked], path):
        return None
    if last.parent is None or last.parent.type != "statement_block":
        return None
    after = [n for n in last.parent.named_children if n.start_byte > last.start_byte]
    if any(n.type != "comment" for n in after):
        return None
    earlier = any(p == path for _, p in checks[:-1])
    if not earlier and any(path in e for e in expected):
        return None  # the plan's own expectation, and the test's only check of it
    return (
        last.start_point.row + 1,
        f"the test case has no such check after its last step, {steps[-1]!r}: remove this line",
    )


def _address_checked(statement: Node, src: bytes) -> str | None:
    """await expect(page).toHaveURL('/cart'); -> /cart, or the pattern as it is written."""
    first = statement.named_children[0]
    if first.type != "await_expression":
        return None
    _, links = _chain(first.named_children[0], src)
    if not links or links[-1][0] != "toHaveURL" or links[-1][1] is None:
        return None
    given = links[-1][1].named_children
    return (_literal(given[0], src) or _text(given[0], src)) if given else None


# ---- methods: neighbouring actions on one page -----------------------------------------------


@dataclass(frozen=True)
class Statement:
    """`await loginPage.usernameField.fill('x');`"""

    number: int  # as the model sees it, from 1
    page: str  # the page object's fixture
    element: str
    op: Op
    argument: str  # code; "" when the action takes none
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Method:
    first: int
    last: int
    name: str


def _statement(node: Node, src: bytes, members: Mapping[str, set[str]]) -> dict[str, Any] | None:
    if node.type != "expression_statement" or node.named_children[0].type != "await_expression":
        return None
    base, links = _chain(node.named_children[0].named_children[0], src)
    page = _text(base, src)
    if len(links) != 2 or links[0][1] is not None or links[0][0] not in members.get(page, set()):
        return None
    method, args = links[1][0], links[1][1]
    if method not in _OPS or args is None:
        return None
    op, wanted = _OPS[method]
    given = args.named_children
    if len(given) != wanted or any(
        g.type not in ("string", "identifier", "member_expression") for g in given
    ):
        return None  # options, or a value a string parameter can't carry
    return {
        "page": page,
        "element": links[0][0],
        "op": op,
        "argument": _text(given[0], src) if given else "",
        "start": node.start_byte,
        "end": node.end_byte,
        "text": _text(node, src),
    }


def runs(code: str, pages: Sequence[PageModel]) -> list[list[Statement]]:
    """Two or more actions after each other on the same page object, with nothing in between: a
    check, a comment or another page ends a run."""
    src = code.encode("utf-8")
    members = {p.fixture: {e.name for e in p.elements} for p in pages}
    found: list[list[Statement]] = []
    number = 0
    for block in _walk(_parser().parse(src).root_node):
        if block.type != "statement_block":
            continue
        run: list[Statement] = []
        for child in block.named_children:
            given = _statement(child, src, members)
            if given is None:
                run = []
                continue
            if not run or run[-1].page != given["page"]:
                run = []
                found.append(run)
            number += 1
            run.append(Statement(number=number, **given))
    return [r for r in found if len(r) > 1]


def _params(steps: Sequence[Statement]) -> list[str | None]:
    """usernameField.fill(…) -> username. One parameter per value, None for a click."""
    out: list[str | None] = []
    taken = set(_UNSAFE_PARAMS)
    for step in steps:
        if not step.argument:
            out.append(None)
            continue
        stem = re.sub(r"(Field|Select)\d*$", "", step.element) or step.element
        if step.op == "press":
            stem = f"{stem[: MAX_NAME - 3]}Key"
        name = _free(f"{stem}Value" if stem in _UNSAFE_PARAMS else stem, taken)
        taken.add(name)
        out.append(name)
    return out


def with_methods(
    code: str, pages: Sequence[PageModel], methods: Sequence[Method]
) -> tuple[str, tuple[PageModel, ...], list[str]]:
    """The spec and page objects with the methods that hold (their names come back too). One that
    does not fit a run, overlaps another or has a taken name is left out: its statements stay."""
    src = code.encode("utf-8")
    by_fixture = {p.fixture: p for p in pages}
    done: set[int] = set()
    edits: list[Edit] = []
    kept: list[str] = []
    for method in methods:
        run = next((r for r in runs(code, pages) if any(s.number == method.first for s in r)), [])
        steps = [s for s in run if method.first <= s.number <= method.last]
        numbers = {s.number for s in steps}
        if len(steps) < 2 or steps[-1].number != method.last or numbers & done:
            continue
        page = by_fixture[steps[0].page]
        params = _params(steps)
        try:
            action = PageAction(
                name=method.name,
                params=tuple(p for p in params if p),
                steps=tuple(
                    ActionStep(element=s.element, op=s.op, arg=p)
                    for s, p in zip(steps, params, strict=True)
                ),
            )
            same = next((a for a in page.actions if a == action), None)
            actions = page.actions if same else (*page.actions, action)
            new = PageModel.model_validate({**page.model_dump(), "actions": [
                a.model_dump() for a in actions
            ]})  # fmt: skip
        except ValidationError:
            continue
        by_fixture[page.fixture] = new
        done |= numbers
        given = ", ".join(s.argument for s in steps if s.argument)
        call = f"await {page.fixture}.{method.name}({given});"
        edits.append((steps[0].start, steps[-1].end, call))
        kept.append(f"{page.name}.{method.name}")
    return _apply(src, edits)[0], tuple(by_fixture.values()), kept


# ---- page objects -> flat --------------------------------------------------------------------


def to_flat(code: str, pages: Sequence[PageModel]) -> str:
    """The test without its page objects: what the model wrote, or could have. A call this can't
    open (its arguments do not fit) stays as it is; the model sees it."""
    src = code.encode("utf-8")
    by_fixture = {p.fixture: p for p in pages}
    edits: list[Edit] = []
    root = _parser().parse(src).root_node
    stack = [root]
    while stack:
        node = stack.pop()
        base, links = _chain(node, src)
        page = by_fixture.get(_text(base, src)) if links and base.type == "identifier" else None
        if page is None:
            stack.extend(reversed(node.named_children))
            continue
        name, args, link = links[0]
        element = next((e for e in page.elements if e.name == name), None)
        action = next((a for a in page.actions if a.name == name), None)
        stack.extend(a for _, a, _ in links[1:] if a is not None)
        if element is not None:
            edits.append((link.start_byte, link.end_byte, render_locator(element.locator)))
        elif name == "goto" and args is not None:
            url = ts_string(page.url_path)
            edits.append((link.start_byte, link.end_byte, f"page.goto({url})"))
        elif action is not None and args is not None and len(links) == 1:
            edits += _opened(page, action, args, node, src)
    edits += _fixture_edit(src, [], drop=list(by_fixture))
    return _apply(src, edits)[0]


def _opened(page: PageModel, action: PageAction, args: Node, call: Node, src: bytes) -> list[Edit]:
    """await loginPage.login('a', b); -> its steps, one statement each."""
    given = [_text(a, src) for a in args.named_children]
    awaited = call.parent
    statement = awaited.parent if awaited is not None else None
    if (
        len(given) != len(action.params)
        or statement is None
        or statement.type != "expression_statement"
    ):
        return []
    values = dict(zip(action.params, given, strict=True))
    locators = {e.name: render_locator(e.locator) for e in page.elements}
    indent = " " * statement.start_point.column
    steps = [
        f"await {locators[s.element]}.{_METHOD[s.op]}"
        f"({ts_string(s.option) if s.option is not None else values.get(s.arg or '', '')});"
        for s in action.steps
    ]
    return [(statement.start_byte, statement.end_byte, f"\n{indent}".join(steps))]


def worked_locators(stored: Mapping[str, Sequence[Mapping[str, str]]]) -> dict[str, list[str]]:
    """locators.json -> page path -> its locators as the page objects would print them."""
    out: dict[str, list[str]] = {}
    for url, entries in stored.items():
        path = urlsplit(url).path.rstrip("/") or "/"
        for entry in entries:
            try:
                spec = parse_locator(entry["locator"])
            except (Unsupported, ValidationError):
                continue
            out.setdefault(path, []).append(render_locator(spec, ""))
    return out
