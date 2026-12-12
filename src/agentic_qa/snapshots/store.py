"""The snapshot store (D85): the pages passing tests saw, by URL and execution.

    <snapshots_dir>/<url-key>/<execution-id>/<test-slug>-<n>.md

- url-key: the URL's path only (origin and port change per run; query and fragment dropped)
- execution-id: <UTC yyyymmddThhmmssZ>-<run_id>, so the newest is a plain sort
- a file is in the Playwright MCP format the exploration snapshots use, so
  `healing.aria.parse` and `automation.pages.snapshot_path` read it unchanged

Only passing tests are stored: a failing test's pages show the broken UI. Self-healing in the
execution-entry workflows reads the newest execution of the failing URL that is NOT this
workflow run (a passing test of the same run shows the new page, without the old element).
"""

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from agentic_qa.analysis.facts import MAX_OLD_PAGE_BYTES, MAX_OLD_PAGES, read_old_pages
from agentic_qa.execution.report import CapturedPage
from agentic_qa.state import TestOutcome, WorkflowState

MAX_KEY_CHARS = 80
_UNSAFE = re.compile(r"[^a-z0-9_-]+")
_EXECUTION = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[a-z0-9-]{1,64}$")


def url_key(url: str) -> str:
    """'http://127.0.0.1:8123/cart/items?x=1' -> 'cart__items'; '/' -> 'root'."""
    path = urlsplit(url).path.strip("/").lower()
    if not path:
        return "root"
    key = "__".join(_UNSAFE.sub("-", part).strip("-") or "-" for part in path.split("/"))
    return key[:MAX_KEY_CHARS]


def execution_id(run_id: str, now: datetime | None = None) -> str:
    return f"{(now or datetime.now(UTC)):%Y%m%dT%H%M%SZ}-{run_id}"


def _slug(text: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", text.lower()))[:60] or "test"


def render(page: CapturedPage) -> str:
    return (
        "### Page\n"
        f"- Page URL: {page.url}\n"
        f"- Page Title: {page.title}\n"
        "### Snapshot\n"
        f"```yaml\n{page.aria.rstrip()}\n```\n"
    )


def save(root: Path, execution: str, pages: Sequence[CapturedPage]) -> int:
    """Write the pages of one execution; returns how many were kept (size-capped)."""
    if not _EXECUTION.fullmatch(execution):
        raise ValueError(f"unsafe execution id {execution!r}")
    root = root.resolve()
    numbers: dict[tuple[str, str], int] = {}
    kept = 0
    for page in pages:
        text = render(page)
        if len(text.encode("utf-8")) > MAX_OLD_PAGE_BYTES:
            continue
        key = url_key(page.url)
        n = numbers[(key, page.test)] = numbers.get((key, page.test), 0) + 1
        folder = root / key / execution
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{_slug(page.test)}-{n:02d}.md").write_text(text, encoding="utf-8")
        kept += 1
    return kept


def latest(root: Path, url: str, *, exclude_run: str) -> tuple[str, ...]:
    """The snapshots of `url` from the newest execution that is not `exclude_run`'s."""
    folder = root.resolve() / url_key(url)
    if not folder.is_dir():
        return ()
    executions = sorted(
        (
            d
            for d in folder.iterdir()
            if d.is_dir()
            and _EXECUTION.fullmatch(d.name)
            and not d.name.endswith(f"-{exclude_run}")
        ),
        key=lambda d: d.name,
        reverse=True,
    )
    if not executions:
        return ()
    files = sorted(executions[0].glob("*.md"))[:MAX_OLD_PAGES]
    return tuple(
        f.read_text(encoding="utf-8", errors="replace")
        for f in files
        if f.is_file() and f.stat().st_size <= MAX_OLD_PAGE_BYTES
    )


def old_pages_for(
    snapshots_dir: Path, state: WorkflowState, outcome: TestOutcome, run_folder: Path
) -> tuple[str, ...]:
    """The 'page before' of a failure. Execution-entry workflows: the store, by the URL the
    test failed on; otherwise (or when the store has nothing): <run>/snapshots/ (D45)."""
    if state.entry == "execution" and outcome.failure_url:
        found = latest(snapshots_dir, outcome.failure_url, exclude_run=state.run_id)
        if found:
            return found
    return read_old_pages(run_folder)
