"""What the browser answered to the testing tools while exploring: facts for the write call.

A snapshot shows a dropdown option's label, not its value, so a spec had to guess it
(SHOP-11 SC-6: 'Name (Z to A)' where the page has 'name_desc').
browser_verify_value answers with the real value.
Pure code: it reads the tool-call trace, the model's own summary is never used.
"""

import json
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

from agentic_qa.state import ToolCall
from agentic_qa.tools.playwright_mcp import PASSWORD_PLACEHOLDER

MAX_CHECKS = 30
MAX_TEXT = 200  # per name or value

_PAGE_URL = re.compile(r"^- Page URL: (\S+)", re.MULTILINE)
# @playwright/mcp 0.0.86, tools/backend/verify.ts
_DONE = re.compile(r"^### Result\s+Done\b", re.MULTILINE)
_OTHER_VALUE = re.compile(r'Expected value ".*", but got "(?P<got>.*)"', re.DOTALL)
_RESULT = re.compile(r"^### Result\s+(?P<text>\S.*)$", re.MULTILINE)
_NO_ITEM = re.compile(r'Item "(?P<item>.*)" not found', re.DOTALL)
_NOT_FOUND = re.compile(r"Element with role .* not found|Text not found", re.DOTALL)


def _quoted(value: object) -> str:
    return json.dumps(str(value)[:MAX_TEXT], ensure_ascii=False)  # one line, whatever it holds


def _value(args: dict[str, Any], result: str) -> str | None:
    wanted = str(args.get("value", ""))
    other = _OTHER_VALUE.search(result)
    if other is None and not _DONE.search(result):
        return None  # blocked, a stale ref: nothing was read
    got = other["got"] if other else wanted
    if any(p in t for p in (PASSWORD_PLACEHOLDER, "{{secret:") for t in (got, wanted)):
        return None  # a password field: never a value to assert
    line = f"{_quoted(args.get('element', ''))} ({args.get('type')}) has value {_quoted(got)}"
    return f"{line}, not {_quoted(wanted)}" if other else line


def _visible(what: str, result: str) -> str | None:
    if _DONE.search(result):
        return f"{what} is visible"
    return f"{what} was not found" if _NOT_FOUND.search(result) else None


def _list(args: dict[str, Any], result: str) -> str | None:
    name = f"list {_quoted(args.get('element', ''))}"
    if _DONE.search(result):  # the tool looks for each item; it does not check their order
        return f"{name} shows {', '.join(_quoted(i) for i in args.get('items') or [])} (any order)"
    missing = _NO_ITEM.search(result)
    return f"{name} does not show {_quoted(missing['item'])}" if missing else None


def _locator(args: dict[str, Any], result: str) -> str | None:
    found = _RESULT.search(result)
    if found is None:
        return None
    return f"Playwright finds {_quoted(args.get('element', ''))} with {found['text'][:MAX_TEXT]}"


def observed_checks(calls: Sequence[ToolCall]) -> list[str]:
    """One line per answered check: '/: "Sort by" (combobox) has value "name_desc", not
    "Name (Z to A)" (after selecting "Name (Z to A)")'."""
    lines: list[str] = []
    path, selected = "", ""
    for call in calls:
        args, result = json.loads(call.args), call.result_excerpt
        line: str | None = None
        if call.name == "browser_verify_value":
            line = _value(args, result)
        elif call.name == "browser_verify_text_visible":
            line = _visible(f"text {_quoted(args.get('text', ''))}", result)
        elif call.name == "browser_verify_element_visible":
            name = _quoted(args.get("accessibleName", ""))
            line = _visible(f"{args.get('role')} {name}", result)
        elif call.name == "browser_verify_list_visible":
            line = _list(args, result)
        elif call.name == "browser_generate_locator":
            line = _locator(args, result)
        elif found := _PAGE_URL.search(result):
            now = urlsplit(found[1]).path or "/"
            if now != path:
                path, selected = now, ""
        values = args.get("values")
        if call.name == "browser_select_option" and values and "### Ran" in result:
            selected = f" (after selecting {', '.join(_quoted(v) for v in values)})"
        if line is not None:
            line = f"{path or '?'}: {line}{selected}"
            if line not in lines:
                lines.append(line)
    return lines[-MAX_CHECKS:]
