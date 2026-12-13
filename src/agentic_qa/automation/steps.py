"""The actions exploration did, as Playwright wrote them: proven steps for the write call (D102).

Playwright MCP answers every action that worked with the code it ran. The locator in it found
exactly one element on the real page. Pure code: it reads the tool-call trace.
"""

import re
from collections.abc import Sequence
from urllib.parse import urlsplit

from agentic_qa.state import ToolCall

MAX_STEPS = 60
MAX_STEP_CHARS = 300

# What changes the page. Not browser_hover, wait_for, snapshot or close; the testing tools
# are <checks> (automation/checks.py).
ACTION_TOOLS = frozenset(
    {
        "browser_navigate",
        "browser_navigate_back",
        "browser_click",
        "browser_type",
        "browser_fill_form",
        "browser_select_option",
        "browser_press_key",
    }
)

_CODE = re.compile(
    r"^### Ran Playwright code\n```js\n(?P<code>.*?)\n```$", re.MULTILINE | re.DOTALL
)
_PAGE_URL = re.compile(r"^- Page URL: (\S+)", re.MULTILINE)
_PREFIX = "await page."


def ran_code(result: str) -> str:
    """The code block of a tool result; '' when it has none (an error, a blocked call)."""
    found = _CODE.search(result)
    return found["code"] if found else ""


def _address(url: str) -> str:
    parts = urlsplit(url)
    return (parts.path or "/") + (f"?{parts.query}" if parts.query else "")


def proven_steps(calls: Sequence[ToolCall]) -> list[str]:
    """In order: "/login: getByRole('button', { name: 'Login' }).click() (then on /inventory)"."""
    steps: list[str] = []
    here = ""
    for call in calls:
        found = _PAGE_URL.search(call.result_excerpt)
        now = _address(found[1]) if found else here
        if call.name in ACTION_TOOLS:
            lines = [
                line.removeprefix(_PREFIX).removesuffix(";")[:MAX_STEP_CHARS]
                for line in call.code.splitlines()
                if line.startswith(_PREFIX)  # not Playwright's comments
            ]
            start = now if call.name == "browser_navigate" else here
            where = f"{urlsplit(start).path}: " if start else ""
            steps += [f"{where}{line}" for line in lines]
            if lines and now != start:
                steps[-1] += f" (then on {now})"
        here = now
    return steps[:MAX_STEPS]
