"""Does a test log in with a password that exists?

The writer never sees a password, so one typed into a spec is made up. SHOP-15, 2026-12-24:
loginPage.login('standard_user', 'secret_sauce') passed every check (they look for the real
password only) and failed at the login when it ran. Pure code: which argument of which page
object action fills a password field comes from the page objects' data.
"""

import re
from collections.abc import Iterator, Sequence

from agentic_qa.state import PageModel, Scenario

_PASSWORD = re.compile(r"pass(?:word|wd|code|phrase)|\bpwd\b", re.IGNORECASE)
# Only where one logs in: a password typed to sign up or to change it is test data
_LOGIN = re.compile(r"log-?_?in|log-?_?on|sign-?_?in|authenticate", re.IGNORECASE)
_LOGGED_IN = re.compile(r"(?<!not )(?<!never )\blogged\W?in\b", re.IGNORECASE)
_LITERAL = re.compile(r"(['\"`])(?:\\.|(?!\1).)*\1", re.DOTALL)


def needs_login(scenario: Scenario) -> bool:
    """Whether the scenario is about what comes after the login: one that checks a refused login
    rightly ends on the login page."""
    said = [*scenario.preconditions, *scenario.steps, *scenario.test_data]
    return scenario.kind == "positive" or any(_LOGGED_IN.search(s) for s in said)


def _arguments(code: str, start: int) -> list[str]:
    """The arguments of a call, from just after its "(". Quotes and brackets are respected."""
    out: list[str] = []
    depth, at, begin = 0, start, start
    while at < len(code):
        if literal := _LITERAL.match(code, at):
            at = literal.end()
            continue
        char = code[at]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                return [*out, code[begin:at].strip()]
            depth -= 1
        elif char == "," and depth == 0:
            out.append(code[begin:at].strip())
            begin = at + 1
        at += 1
    return []


def _typed(argument: str, code: str) -> str | None:
    """The literal an argument is, also through `const password = '...'`."""
    if _LITERAL.fullmatch(argument):
        return argument
    if re.fullmatch(r"[A-Za-z_$][\w$]*", argument):
        found = re.search(
            rf"\b(?:const|let|var)\s+{re.escape(argument)}\s*(?::\s*\w+\s*)?=\s*"
            rf"({_LITERAL.pattern.replace('1', '2')})",
            code,
        )
        return found[1] if found else None
    return None


def _password_actions(pages: Sequence[PageModel]) -> Iterator[tuple[str, str, int]]:
    """(fixture, action, index of the argument that fills a password field) of each login."""
    for page in pages:
        for action in page.actions:
            if not any(_LOGIN.search(t) for t in (action.name, page.name, page.url_path)):
                continue
            for step in action.steps:
                if step.op != "fill" or step.arg not in action.params:
                    continue
                if _PASSWORD.search(step.element) or _PASSWORD.search(step.arg):
                    yield page.fixture, action.name, action.params.index(step.arg)


def typed_passwords(code: str, pages: Sequence[PageModel]) -> list[tuple[int, str]]:
    """(line, the call) of every login in a spec that gets a password written in the code."""
    found = []
    for fixture, action, index in _password_actions(pages):
        for call in re.finditer(rf"\b{re.escape(fixture)}\s*\.\s*{re.escape(action)}\s*\(", code):
            arguments = _arguments(code, call.end())
            if index < len(arguments) and _typed(arguments[index], code):
                found.append((code.count("\n", 0, call.start()) + 1, f"{fixture}.{action}(...)"))
    return sorted(set(found))


def typed_password_fields(code: str, pages: Sequence[PageModel]) -> list[tuple[int, str]]:
    """The same for a spec that fills the field itself: loginPage.passwordField.fill('...')."""
    found = []
    for page in pages:
        if not any(_LOGIN.search(t) for t in (page.name, page.url_path)):
            continue
        for element in page.elements:
            named = (element.name, element.locator.target.value or "")
            if not any(_PASSWORD.search(n) for n in named):
                continue
            use = rf"\b{re.escape(page.fixture)}\s*\.\s*{re.escape(element.name)}\s*\.\s*fill\s*\("
            for call in re.finditer(use, code):
                arguments = _arguments(code, call.end())
                if arguments and _typed(arguments[0], code):
                    line = code.count("\n", 0, call.start()) + 1
                    found.append((line, f"{page.fixture}.{element.name}.fill(...)"))
    return sorted(set(found))
