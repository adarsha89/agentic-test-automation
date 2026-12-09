"""Patch a COPY (self-healing.md §4.3 step 5-6, §4.4). Code only.

A heal replaces ONE element's LocatorSpec in its PageModel and re-renders the page object.
Assertions live only in specs (D50) and specs are never touched, so a heal can't weaken an
assertion; the checks below prove the change is exactly that one constructor line.
"""

import difflib
import re
from collections.abc import Sequence

from agentic_qa.automation.pages import render_page
from agentic_qa.state import GeneratedPage, GeneratedScript, LocatorSpec

_TEST_PARAMS = re.compile(r"async\s*\(\s*\{([^}]*)\}")


class PatchError(ValueError):
    """The patch is not exactly one element's locator: never shown to a human."""


def patched_page(page: GeneratedPage, element: str, spec: LocatorSpec) -> GeneratedPage:
    elements = tuple(
        e.model_copy(update={"locator": spec}) if e.name == element else e
        for e in page.model.elements
    )
    model = page.model.model_copy(update={"elements": elements})
    model = type(model).model_validate(model.model_dump())  # re-run the validators
    return GeneratedPage(path=page.path, model=model, code=render_page(model))


def diff(old: GeneratedPage, new: GeneratedPage) -> str:
    return "".join(
        difflib.unified_diff(
            old.code.splitlines(keepends=True),
            new.code.splitlines(keepends=True),
            fromfile=f"a/{old.path}",
            tofile=f"b/{new.path}",
            n=0,
        )
    )


def check_scope(old: GeneratedPage, new: GeneratedPage, element: str) -> None:
    """§4.4 diff scope: only that element's locator differs, and the TypeScript diff is that
    element's one constructor line."""
    before = {e.name: e for e in old.model.elements}
    after = {e.name: e for e in new.model.elements}
    if before.keys() != after.keys() or old.model.actions != new.model.actions:
        raise PatchError("the patch changed the page's elements or actions")
    if old.model.name != new.model.name or old.model.url_path != new.model.url_path:
        raise PatchError("the patch changed the page itself")
    changed = [n for n in before if before[n] != after[n]]
    if changed != [element]:
        raise PatchError(f"the patch changed {changed}, not only {element}")
    if before[element].model_copy(update={"locator": after[element].locator}) != after[element]:
        raise PatchError("the patch changed more than the locator")
    removed = [line for line in old.code.splitlines() if line not in new.code.splitlines()]
    added = [line for line in new.code.splitlines() if line not in old.code.splitlines()]
    prefix = f"    this.{element} = "
    if (
        len(removed) != 1
        or len(added) != 1
        or not all(line.startswith(prefix) for line in removed + added)
    ):
        raise PatchError("the rendered diff is not exactly the element's constructor line")


def affected_specs(
    scripts: Sequence[GeneratedScript], page: GeneratedPage, failing: str | None = None
) -> list[GeneratedScript]:
    """Blast radius (§4.3 step 6): every spec whose test asks for the page's fixture."""
    fixture = page.model.fixture
    out = []
    for script in scripts:
        params = {
            name.strip().split(":")[0].strip()
            for match in _TEST_PARAMS.findall(script.code)
            for name in match.split(",")
        }
        if fixture in params or script.path == failing:
            out.append(script)
    return out
