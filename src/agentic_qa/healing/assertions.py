"""Repair an assertion that compares the right state the wrong way (D99). Code only, no model.

A value mismatch is a product bug until something proves otherwise. The proof is the ARIA
snapshot taken at the failure: the page already SHOWS the state the assertion expects, and
only the check can't see it. Four cases, recorded on Playwright 1.65.2 (2026-12-12):

- option_value     toHaveValue('Name (Z to A)') on a <select> whose selected option is
                   "Name (Z to A)": its value attribute is what Playwright received
- selected_option  toHaveText('Name (Z to A)') on that <select>: check its selected option
- option_list      toHaveText(['Name (A to Z)', …]) on a <select>: check its options
- input_value      toHaveText('abc') on a text field that shows abc: an input has a value

Anything else (another option is selected, an option is missing, a wrong total) gives no fix.
The expected state never changes, so a repair can't hide a product bug.
"""

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_qa.analysis.facts import signal
from agentic_qa.automation.pages import ts_string
from agentic_qa.healing.aria import AriaNode, parse
from agentic_qa.state import GeneratedPage, GeneratedScript, PageElement, TestOutcome

_STR = r"""(?:'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")"""
# One whole statement on a bare page-object element: no .not, no .first(), literals only.
_ASSERTION = re.compile(
    r"[ \t]*await expect\(\s*(?P<fixture>[a-z]\w*)\.(?P<element>[a-z]\w*)\s*\)\s*"
    r"\.(?P<matcher>toHaveText|toHaveValue)\(\s*"
    rf"(?:(?P<one>{_STR})|\[\s*(?P<many>{_STR}(?:\s*,\s*{_STR})*)\s*,?\s*\])"
    r"\s*(?:,\s*\{[^{}]*\}\s*,?\s*)?\)\s*;"
)
_RECEIVED = re.compile(r'^\s*Received:\s+("(?:[^"\\\n]|\\.)*")\s*$', re.M)
_SELECT_ROLES = frozenset({"combobox", "listbox"})
_INPUT_ROLES = frozenset({"textbox", "searchbox", "spinbutton"})


@dataclass(frozen=True)
class AssertionFix:
    kind: str  # option_value | selected_option | option_list | input_value
    start: int  # the statement's place in the spec
    end: int
    old: str
    new: str
    proof: str  # what the snapshot shows, for the model, the human and the report


def _literal(token: str) -> str:
    return re.sub(r"\\(.)", r"\1", token[1:-1])


def _literals(code: str) -> list[str]:
    return [_literal(t) for t in re.findall(_STR, code)]


def _node(
    element: PageElement, nodes: Sequence[AriaNode], roles: frozenset[str]
) -> AriaNode | None:
    """The element's own node: the one control of that kind with its name (or the only one)."""
    target = element.locator.target
    if target.role is not None and target.role not in roles:
        return None
    name = target.name if target.role is not None else target.label
    hits = [n for n in nodes if n.role in roles and (name is None or n.name == name)]
    return hits[0] if len(hits) == 1 else None


def _received(error: str) -> str | None:
    found = _RECEIVED.search(error)
    if found is None:
        return None
    try:
        return str(json.loads(found.group(1)))
    except ValueError:
        return None


def find_fix(
    outcome: TestOutcome,
    scripts: Sequence[GeneratedScript],
    pages: Sequence[GeneratedPage],
    page_at_failure: str,
    scenario_text: str = "",
) -> AssertionFix | None:
    """The repair the snapshot proves, or None: then the mismatch stays a possible bug."""
    if signal(outcome) != "value_mismatch" or not page_at_failure:
        return None
    file, _, number = (outcome.error_location or "").rpartition(":")
    script = next((s for s in scripts if s.path == file), None)
    if script is None or not number.isdigit():
        return None
    lines = script.code.splitlines(keepends=True)
    if not 1 <= int(number) <= len(lines):
        return None
    start = sum(len(line) for line in lines[: int(number) - 1])
    m = _ASSERTION.match(script.code, start)
    if m is None:
        return None
    page = next((p for p in pages if p.model.fixture == m["fixture"]), None)
    element = (
        next((e for e in page.model.elements if e.name == m["element"]), None) if page else None
    )
    if element is None:
        return None

    nodes = parse(page_at_failure)
    subject = f"{m['fixture']}.{m['element']}"

    def fix(kind: str, target: str, matcher: str, expected: str, proof: str) -> AssertionFix:
        new = f"  await expect({target}).{matcher}({expected});"
        return AssertionFix(kind, m.start(), m.end(), m.group(0), new, proof)

    if (control := _node(element, nodes, _SELECT_ROLES)) is not None:
        options = [n for n in nodes if n.role == "option" and _inside(n, control, nodes)]
        labels = [o.name for o in options]
        if m["many"] is not None:
            if m["matcher"] != "toHaveText" or _literals(m["many"]) != labels:
                return None
            texts = ", ".join(ts_string(t) for t in labels)
            return fix(
                "option_list",
                f"{subject}.getByRole('option')",
                "toHaveText",
                f"[{texts}]",
                f"{control.role} {control.name!r} lists exactly the expected options",
            )
        selected = [o.name for o in options if o.selected]
        expected = _literal(m["one"])
        if len(selected) != 1:
            return None
        shown = f"option {selected[0]!r} is [selected] in {control.role} {control.name!r}"
        if m["matcher"] == "toHaveText":
            if expected != selected[0]:
                return None
            return fix(
                "selected_option",
                f"{subject}.getByRole('option', {{ selected: true }})",
                "toHaveText",
                ts_string(expected),
                shown,
            )
        if expected not in labels:
            # A guessed value ('za'): the option the test means is the last one it chose. A
            # value the scenario itself names is a requirement, never replaced.
            chosen = [t for t in _literals(script.code[:start]) if t in labels]
            if not chosen or expected in scenario_text:
                return None
            expected = chosen[-1]
        value = _received(outcome.error or "")
        if expected != selected[0] or not value:
            return None
        return fix(
            "option_value",
            subject,
            "toHaveValue",
            ts_string(value),
            f"{shown}, and its value is {value!r}",
        )

    if (control := _node(element, nodes, _INPUT_ROLES)) is not None and m["one"] is not None:
        expected = _literal(m["one"])
        if m["matcher"] == "toHaveText" and expected and control.text == expected:
            return fix(
                "input_value",
                subject,
                "toHaveValue",
                ts_string(expected),
                f"{control.role} {control.name!r} shows {expected!r} as its value",
            )
    return None


def _inside(node: AriaNode, ancestor: AriaNode, nodes: Sequence[AriaNode]) -> bool:
    parent = node.parent
    while parent is not None:
        if parent == ancestor.index:
            return True
        parent = nodes[parent].parent
    return False


def apply_fix(script: GeneratedScript, fix: AssertionFix) -> GeneratedScript:
    """Exactly that one statement; everything else keeps its bytes."""
    if script.code[fix.start : fix.end] != fix.old:
        raise ValueError(f"{script.path} changed since the fix was found")
    code = script.code[: fix.start] + fix.new + script.code[fix.end :]
    return script.model_copy(update={"code": code})


def diff(old: GeneratedScript, new: GeneratedScript) -> str:
    return "".join(
        difflib.unified_diff(
            old.code.splitlines(keepends=True),
            new.code.splitlines(keepends=True),
            fromfile=f"a/{old.path}",
            tofile=f"b/{new.path}",
            n=0,
        )
    )
