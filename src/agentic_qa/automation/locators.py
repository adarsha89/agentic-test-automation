"""<run>/locators.json: the locators Playwright generated while exploring, for the write step.

    {"<page URL>": [{"element": "Login button", "locator": "getByRole('button', …)"}]}

Written by agents/explore_and_enhance_scenarios.py, read by agents/automation.py. The writer
describes page objects as data, so each locator is also shown as that data (`locator_data`).
Page content can end up in it (element names): data for the prompt, never code that runs.
"""

import json
import threading
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from agentic_qa.automation.pages import snapshot_elements, snapshot_path
from agentic_qa.automation_repo.locators import Unsupported, parse_locator

LOCATORS_FILE = "locators.json"
MAX_LOCATORS = 80  # in the write prompt
MAX_LOCATOR_CHARS = 500
_LOCATOR_LOCK = threading.Lock()
# what a user acts on: its label is often a text on the page, too
CONTROL_ROLES = frozenset(
    {
        "button", "checkbox", "combobox", "link", "listbox", "radio", "searchbox", "slider",
        "spinbutton", "switch", "textbox",
    }
)  # fmt: skip


def load_locators(path: Path) -> dict[str, list[dict[str, str]]]:
    if not path.is_file():
        return {}
    pages: dict[str, list[dict[str, str]]] = json.loads(path.read_text(encoding="utf-8"))
    return pages


def reset_locators(path: Path) -> None:
    path.unlink(missing_ok=True)


def add_locator(path: Path, page: str, element: str, locator: str) -> None:
    """Store a locator under its page, once."""
    # Scenario explorers share one file and may add locators at the same time. Serialize the
    # read/modify/write so one successful verification cannot erase another's evidence.
    with _LOCATOR_LOCK:
        pages = load_locators(path)
        entries = pages.setdefault(page, [])
        if any(e["locator"] == locator for e in entries):
            return
        entries.append({"element": element, "locator": locator})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")


def locator_aliases(element: str, locator: str) -> set[str]:
    """Names by which a successfully stored locator can be matched to a test step."""
    names = {element}
    data = json.loads(locator_data(locator) or "{}")
    target = data.get("target", {})
    if isinstance(target, dict):
        names.update(
            value
            for key in ("name", "text", "label", "placeholder", "alt_text", "title", "test_id")
            if isinstance((value := target.get(key)), str) and value.strip()
        )
    return {name for name in names if name.strip()}


def copy_locators(source: Path, target: Path, paths: Collection[str]) -> None:
    """Only the locators of the pages with these URL paths."""
    kept = {
        page: entries
        for page, entries in load_locators(source).items()
        if (urlsplit(page).path.rstrip("/") or "/") in paths
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")


def _without_exact(value: Any) -> Any:
    """Playwright's generator leaves `exact` out when the name is unique without it. The page
    objects match the whole name by default, which finds the same element."""
    if isinstance(value, dict):
        return {k: _without_exact(v) for k, v in value.items() if k != "exact"}
    return value


def locator_data(locator: str) -> str | None:
    """getByRole('button', { name: 'Login' }) -> {"target": {"role": "button", "name":
    "Login"}}: a page element's `locator`, as the writer must answer it. None: page objects
    can't express it (nth, first, a pattern)."""
    try:
        spec = parse_locator(locator)
    except (Unsupported, ValidationError):
        return None
    data = spec.model_dump(exclude_none=True, exclude_defaults=True)
    return json.dumps(_without_exact(data), ensure_ascii=False)


def hosted_data(data: str) -> str:
    """The same data as a HOSTED model answers it (state.HostedLocator): {"target":
    {"strategy": "role", "role": "button", "value": "Login"}}."""

    def one(locator: dict[str, Any]) -> dict[str, Any]:
        if "role" in locator:
            found = {"strategy": "role", "role": locator["role"], "value": locator.get("name")}
            return {k: v for k, v in found.items() if v is not None}
        ((strategy, value),) = locator.items()
        return {"strategy": strategy, "value": value}

    spec = json.loads(data)
    return json.dumps(
        {k: one(v) if isinstance(v, dict) else v for k, v in spec.items()}, ensure_ascii=False
    )


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _control_names(entries: list[dict[str, str]]) -> set[str]:
    """What the page's controls are called: by the explorer and by their accessible name."""
    names: set[str] = set()
    for e in entries:
        target = json.loads(locator_data(e["locator"]) or "{}").get("target", {})
        if target.get("role") in CONTROL_ROLES or "label" in target or "placeholder" in target:
            found = (
                e["element"],
                target.get("name"),
                target.get("label"),
                target.get("placeholder"),
            )
            names |= {_key(n) for n in found if n}
    return names


def locator_lines(
    path: Path, *, snapshots: Sequence[str] = (), hosted: bool = False, code_only: bool = False
) -> list[str]:
    """A text named like a control of its page is left out: checking that "First Name" is
    visible stores the LABEL's text, and a writer that takes it for the field can't fill it
    (SHOP-15, 2026-12-23). Controls are read from both saved locator entries and the page
    snapshots: a text-only verification may be the only locator entry for a control.

    A locator stored twice for a page is shown once: the page capture and the explorer write
    the same one with other quotes and another element name (SHOP-15, 2026-12-25).

    In exploring order: "/login: Login button: getByRole('button', { name: 'Login' }) ->
    {"target": …}", the data in the format the writer answers in (hosted: a hosted model's).
    code_only: without the data, for a writer that answers in Playwright code; a locator that
    page objects can't express is then left out, the writer could not use it.
    CSS and XPath locators are left out: page objects never use them."""
    snapshot_controls: dict[str, set[str]] = {}
    for snapshot in snapshots:
        page = snapshot_path(snapshot)
        if page is None:
            continue
        controls = snapshot_controls.setdefault(page, set())
        controls.update(
            _key(name) for role, name in snapshot_elements(snapshot) if role in CONTROL_ROLES
        )

    lines: list[str] = []
    listed: set[tuple[str, str]] = set()  # (page path, locator)
    for page, entries in load_locators(path).items():
        page_path = urlsplit(page).path.rstrip("/") or "/"
        controls = _control_names(entries) | snapshot_controls.get(page_path, set())
        for e in entries:
            if not e["locator"].startswith("getBy"):
                continue
            data = locator_data(e["locator"])
            target = json.loads(data or "{}").get("target", {})
            text_target = _key(target.get("text", ""))
            if e["locator"].startswith("getByText(") and (
                _key(e["element"]) in controls or text_target in controls
            ):
                continue
            same = (page_path, data or e["locator"])
            if same in listed:
                continue
            listed.add(same)
            element = " ".join(e["element"].split())
            line = f"{urlsplit(page).path or '/'}: {f'{element}: ' if element else ''}"
            line += " ".join(e["locator"].split())
            if code_only and data is None:
                continue
            shown = None if code_only else hosted_data(data) if data and hosted else data
            whole = f"{line} -> {shown}" if shown else line
            # never half of the data: too long, only the locator is shown
            lines.append(whole if len(whole) <= MAX_LOCATOR_CHARS else line[:MAX_LOCATOR_CHARS])
    return lines[:MAX_LOCATORS]
