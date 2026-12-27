"""What code knows about one failed test, before any model sees it (D33). No model here.

Every text gathered here is UNTRUSTED (error messages and page snapshots contain page
content): the agent puts each into its own delimited block, and the prompt says it is data.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from agentic_qa.state import (
    GeneratedPage,
    GeneratedScript,
    Scenario,
    Signal,
    TestOutcome,
    TestPlan,
)

MAX_CONTEXT_FILE_BYTES = 200_000  # error-context.md is read only below this size
MAX_PAGE_CHARS = 8000  # the ARIA snapshot that goes into the prompt
MAX_SPEC_CHARS = 8000

_NOT_FOUND = re.compile(r"element\(s\) not found|resolved to 0 elements", re.I)
# Every call log says "waiting for getBy…", found or not: only a wait that never resolved
# to an element means "missing" (recorded 2026-12-08: a toHaveText mismatch has both lines).
_WAITING = re.compile(r"waiting for (get_?by|locator)", re.I)
# the test's own limit, or that of one click or fill (actionTimeout, playwright.config.ts)
_TIMEOUT = re.compile(r"Test timeout of|\bTimeout \d+ms exceeded")
_RESOLVED = re.compile(r"resolved to \d+ elements?|locator resolved to", re.I)
# "Expected: …\nReceived: …", or the diff form of an array/object ("- Expected  - 4\n
# + Received  + 4", recorded 2026-12-08 for toHaveText([...])).
_MISMATCH = re.compile(r"^[\s+-]*Expected[^\n]*\n[\s+-]*Received", re.M)
_YAML = re.compile(r"```yaml\n(.*?)```", re.S)
# The locator of the failing call, as Playwright printed it (assertion / action call log).
_LOCATOR = re.compile(r"^\s*(?:Locator:\s+|- waiting for )((?:getBy|locator\()\S.*?)\s*$", re.M)
_ROLE_ARG = re.compile(r"getByRole\('([a-z]+)'")
_SNAPSHOT_ROLE = re.compile(r"^\s*- ([a-z]+)\b", re.M)
_FULL_PAGE = re.compile(r"^\s*- (main|banner)\b", re.M)  # not a single found element
_TEST_PARAMS = re.compile(r"async\s*\(\s*\{([^}]*)\}")  # test('…', async ({ page, loginPage })
# The LAST getBy… call of a printed locator (the target of a chain), with its first string
# argument and the options object: getByRole('button', { name: 'Login', exact: true })
_LAST_CALL = re.compile(
    r"getBy(Role|Text|Label|Placeholder|AltText|Title|TestId)\('((?:[^'\\]|\\.)*)'"
    r"(?:,\s*\{([^}]*)\})?\)(?!.*getBy)"
)
_OPT_NAME = re.compile(r"name:\s*'((?:[^'\\]|\\.)*)'")
_NAMED_NODE = re.compile(r'^\s*- ([a-z]+) "((?:[^"\\]|\\.)*)"', re.M)  # - button "Login"
_PLACEHOLDER = re.compile(r'/placeholder: "((?:[^"\\]|\\.)*)"')
_PAGE_URL = re.compile(r"^- Page URL: (\S+)", re.M)
FORM_ROLES = frozenset(
    {"textbox", "searchbox", "combobox", "spinbutton", "checkbox", "radio", "switch", "slider"}
)
MAX_OLD_PAGES = 12  # exploration snapshots kept per run (Step 6 saves at most this many)
MAX_OLD_PAGE_BYTES = 200_000


@dataclass(frozen=True)
class FailureFacts:
    outcome: TestOutcome
    scenario: Scenario | None
    spec_code: str  # the approved spec that ran ("" if unknown)
    page_at_failure: str  # ARIA snapshot from error-context.md ("" if missing)
    signal: Signal
    # POM (Step 6 revision): the page objects the spec uses, where its locators live
    page_objects: str = ""
    # The ARIA snapshots the Automation Agent saw when it wrote the test (D45, P8-1)
    old_pages: tuple[str, ...] = ()

    @property
    def page_before(self) -> str:
        """The snapshots of the failing page the test was written from (all of them when none
        has its URL path), for the model to read first (D99)."""
        path = urlsplit(self.outcome.failure_url or "").path.rstrip("/") or "/"
        same = [p for p in self.old_pages if self.outcome.failure_url and _path(p) == path]
        text = "\n\n".join(p.strip() for p in same or self.old_pages)
        return text[:MAX_PAGE_CHARS]

    @property
    def missing_locator(self) -> str | None:
        """The locator that matched nothing (element_missing only), as Playwright printed it."""
        if self.signal != "element_missing":
            return None
        return printed_locator(self.outcome.error)

    @property
    def missing_role(self) -> str | None:
        """The ARIA role the missing locator asks for, if NO element with that role is on the
        full page at failure. A benign rename keeps the role; a missing role means the page is
        in another state than the test expects (a human must look)."""
        locator = self.missing_locator
        roles = _ROLE_ARG.findall(locator or "")
        if not roles or not _FULL_PAGE.search(self.page_at_failure):
            return None
        on_page = set(_SNAPSHOT_ROLE.findall(self.page_at_failure))
        return roles[-1] if roles[-1] not in on_page else None

    @property
    def matched_before(self) -> bool | None:
        """Did the locator that matches nothing now match a page the test was WRITTEN from?
        True: the application changed (ui_drift). False: the script was wrong from the start
        (locator_issue). None: not knowable (no old pages, no missing locator, or a test id /
        title, which ARIA snapshots don't show). A fact computed by code (P8-1)."""
        locator = self.missing_locator
        if locator is None or not self.old_pages:
            return None
        answers = [locator_on_page(locator, page) for page in self.old_pages]
        if any(a is True for a in answers):
            return True
        return False if answers and all(a is False for a in answers) else None


def _path(snapshot: str) -> str | None:
    found = _PAGE_URL.search(snapshot)
    return (urlsplit(found.group(1)).path.rstrip("/") or "/") if found else None


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def _same(found: str, wanted: str, *, exact: bool) -> bool:
    """Playwright's name/text matching: exact = full string; else case-insensitive substring
    (whitespace collapsed)."""
    a, b = " ".join(found.split()), " ".join(wanted.split())
    return a == b if exact else b.lower() in a.lower()


def locator_on_page(locator: str, snapshot: str) -> bool | None:
    """Would this printed locator's TARGET match something in an ARIA snapshot?
    None when a snapshot can't tell (test id, title) or the locator isn't a getBy… call."""
    call = _LAST_CALL.search(locator)
    if call is None:
        return None
    kind, arg, options = call.group(1), _unescape(call.group(2)), call.group(3) or ""
    exact = "exact: true" in options
    nodes = [(role, _unescape(name)) for role, name in _NAMED_NODE.findall(snapshot)]
    if kind == "Role":
        name = _OPT_NAME.search(options)
        if name is None:  # a role without a name: any node of that role
            return re.search(rf"^\s*- {re.escape(arg)}\b", snapshot, re.M) is not None
        wanted = _unescape(name.group(1))
        return any(r == arg and _same(n, wanted, exact=exact) for r, n in nodes)
    if kind == "Label":  # a labelled control's accessible name is its label
        return any(r in FORM_ROLES and _same(n, arg, exact=exact) for r, n in nodes)
    if kind == "AltText":
        return any(r == "img" and _same(n, arg, exact=exact) for r, n in nodes)
    if kind == "Placeholder":
        return any(_same(p, arg, exact=exact) for p in _PLACEHOLDER.findall(snapshot))
    if kind == "Text":
        texts = [n for _, n in nodes] + re.findall(r":\s*(.+)$", snapshot, re.M)
        return any(_same(t.strip().strip('"'), arg, exact=exact) for t in texts)
    return None  # TestId, Title: not in ARIA snapshots


def read_old_pages(run_folder: Path) -> tuple[str, ...]:
    """<run>/snapshots/NN.md, written by the Automation Agent (D45), size-capped."""
    folder = (run_folder / "snapshots").resolve()
    if not folder.is_relative_to(run_folder.resolve()) or not folder.is_dir():
        return ()
    files = sorted(folder.glob("*.md"))[:MAX_OLD_PAGES]
    return tuple(
        f.read_text(encoding="utf-8", errors="replace")
        for f in files
        if f.is_file() and f.stat().st_size <= MAX_OLD_PAGE_BYTES
    )


def printed_locator(error: str | None) -> str | None:
    """The failing call's locator as Playwright printed it ("Locator: …" / "waiting for …")."""
    found = _LOCATOR.findall(error or "")
    return found[-1] if found else None


def signal(outcome: TestOutcome) -> Signal:
    """A fact about the error text, never a judgement about its cause.

    - element_missing: the locator never matched (assertion "element(s) not found", or the
      test timed out while still waiting for a locator that never resolved)
    - value_mismatch: an element/page WAS found and showed another value ("Expected … /
      Received …", or Playwright's "- Expected / + Received" diff)
    - timeout: the test ran out of time for another reason
    """
    text = outcome.error or ""
    if _NOT_FOUND.search(text):
        return "element_missing"
    if _MISMATCH.search(text):  # a value was received: something was found
        return "value_mismatch"
    if _WAITING.search(text) and not _RESOLVED.search(text):
        # A click on a renamed button waits until the TEST times out: the status is then
        # timedOut, but the fact that matters is that the locator matched nothing.
        return "element_missing"
    if outcome.status == "timedOut" or _TIMEOUT.search(text):
        return "timeout"
    return "other"


def page_snapshot(error_context: str) -> str:
    """The ARIA snapshot from Playwright's error-context.md, nothing else.

    - "# Page snapshot" (written when the locator matched nothing): the whole page
    - otherwise (the element WAS found, e.g. a value mismatch) Playwright writes only that
      element's snapshot (recorded 2026-12-08: `- text: "2"` for the cart badge)
    The file also starts with "# Instructions" written for an AI assistant ("Explain why…"):
    those are not the page and must not reach the model as if they were.
    """
    _, has_page, page_part = error_context.partition("# Page snapshot")
    blocks = _YAML.findall(page_part) if has_page else _YAML.findall(error_context)
    return blocks[0].strip()[:MAX_PAGE_CHARS] if blocks else ""


def read_page_at_failure(outcome: TestOutcome, run_folder: Path) -> str:
    """error-context.md of this test, resolved INSIDE the run folder again and size-capped."""
    if not outcome.error_context:
        return ""
    folder = run_folder.resolve()
    path = (folder / outcome.error_context).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        return ""
    if path.stat().st_size > MAX_CONTEXT_FILE_BYTES:
        return ""
    return page_snapshot(path.read_text(encoding="utf-8", errors="replace"))


def find_script(outcome: TestOutcome, scripts: Sequence[GeneratedScript]) -> str:
    """The approved spec of this test: by scenario id, else by the error location's file."""
    for script in scripts:
        if outcome.test_id in script.scenario_ids:
            return script.code[:MAX_SPEC_CHARS]
    file = (outcome.error_location or "").rsplit(":", 1)[0]
    for script in scripts:
        if script.path == Path(file).name:
            return script.code[:MAX_SPEC_CHARS]
    return ""


def find_page_objects(outcome: TestOutcome, spec_code: str, pages: Sequence[GeneratedPage]) -> str:
    """The code of the page objects the spec asks for as fixtures, plus the one the error
    points at (an action failing inside a page object: `pages/cart.page.ts:8`)."""
    params = {
        name.strip().split(":")[0].strip()
        for match in _TEST_PARAMS.findall(spec_code)
        for name in match.split(",")
    }
    failed_in = (outcome.error_location or "").rsplit(":", 1)[0]
    used = [p for p in pages if p.model.fixture in params or p.path == failed_in]
    text = "\n\n".join(f"// {p.path}\n{p.code}" for p in used)
    return text[:MAX_SPEC_CHARS]


def find_scenario(outcome: TestOutcome, plan: TestPlan | None) -> Scenario | None:
    if plan is None:
        return None
    return next((s for s in plan.scenarios if s.id == outcome.test_id), None)


def build_facts(
    outcome: TestOutcome,
    run_folder: Path,
    scripts: Sequence[GeneratedScript],
    plan: TestPlan | None,
    pages: Sequence[GeneratedPage] = (),
    old_pages: Sequence[str] | None = None,
    *,
    code: tuple[str, str] | None = None,
) -> FailureFacts:
    """old_pages: the snapshots the test was written from; None = read <run>/snapshots/.
    code: (spec, page objects) of a team-repo test (D87), read from its copy."""
    spec_code = code[0][:MAX_SPEC_CHARS] if code else find_script(outcome, scripts)
    page_objects = (
        code[1][:MAX_SPEC_CHARS] if code else find_page_objects(outcome, spec_code, pages)
    )
    return FailureFacts(
        outcome=outcome,
        scenario=find_scenario(outcome, plan),
        spec_code=spec_code,
        page_at_failure=read_page_at_failure(outcome, run_folder),
        signal=signal(outcome),
        page_objects=page_objects,
        old_pages=tuple(old_pages) if old_pages is not None else read_old_pages(run_folder),
    )


def error_summary(error: str | None) -> str:
    """For a person (and the writer, after "Review the failed run"): the error's first line,
    its first Expected / Received lines, then the next error it names (a strict-mode
    violation): what was checked, and why it failed."""
    lines = [line.strip() for line in (error or "").splitlines() if line.strip()]
    if not lines:
        return ""
    picked = [lines[0]]
    for prefix in ("Expected", "Received", "Error:"):
        if found := next((x for x in lines[1:] if x.startswith(prefix)), None):
            picked.append(found)
    return " | ".join(picked)[:300]
