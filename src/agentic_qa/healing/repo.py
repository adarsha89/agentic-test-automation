"""Healing the team repo's page objects (D90): locate the broken element, gate a patch.

§4.0 holds as for generated page objects: the element is found twice and both must agree:
- by text: the locator Playwright printed equals render_locator(spec, "") of the element
  (parsed from the constructor by automation_repo.locators)
- by location: the line at error_location names it: `this.<element>.<op>(` in a page file,
  `<variable>.<element>` in a spec, where `<variable> = new <Class>(page)`
"""

import os
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from agentic_qa.analysis.facts import printed_locator
from agentic_qa.automation.gate import MAX_ERROR_CHARS, GateResult
from agentic_qa.automation_repo.locators import RepoElement, printed
from agentic_qa.engine.config import EngineConfig
from agentic_qa.healing.locate import _MATCHER, _PAGE_USE, _SPEC_OP, NotFound, OldElement, _line
from agentic_qa.state import PageElement, TestOutcome

_NEW = re.compile(r"\b([a-zA-Z_$][\w$]*)\s*=\s*new\s+([A-Z][\w$]*)\s*\(")
_USE = re.compile(r"\b([a-zA-Z_$][\w$]*)\.([a-z][A-Za-z0-9]*)\b")
_ESCAPE = re.compile(r"\\(.)")


def locate_repo(
    outcome: TestOutcome, elements: Sequence[RepoElement], read: Callable[[str], str]
) -> tuple[OldElement, RepoElement]:
    """read(copy-relative path) -> the file's text. Raises NotFound."""
    error_locator = printed_locator(outcome.error)
    if error_locator is None:
        raise NotFound("the error names no locator")
    file, _, number = (outcome.error_location or "").rpartition(":")
    if not file or not number.isdigit():
        raise NotFound(f"bad error location {outcome.error_location!r}")
    texts = [e for e in elements if printed(e) == error_locator]
    if not texts:
        unsupported = [e.qualified for e in elements if e.spec is None]
        hint = f" (not modelled: {', '.join(unsupported[:5])})" if unsupported else ""
        raise NotFound(f"no page-object element renders to {error_locator}{hint}")
    line = _line(read(file), int(number))
    op = matcher = expected = None
    if any(e.page_path == file for e in elements):  # an action inside a page object
        uses = _PAGE_USE.findall(line)
        if len(uses) != 1:
            raise NotFound(f"{outcome.error_location} names {len(uses)} elements")
        name, op = uses[0]
        hits = [e for e in elements if e.page_path == file and e.name == name]
    else:  # a spec: `<variable>.<element>` with `<variable> = new <Class>(page)`
        classes = dict(_NEW.findall(read(file)))
        hits = [
            e
            for var, name in _USE.findall(line)
            if var in classes
            for e in elements
            if e.class_name == classes[var] and e.name == name
        ]
        if m := _MATCHER.search(line):
            matcher = m.group(1)
            expected = _ESCAPE.sub(r"\1", m.group(2)) if m.group(2) else None
        if m := _SPEC_OP.search("." + line.strip()):
            op = m.group(3)
        hits = [h for h in hits if h in texts]
    if len(hits) != 1:
        raise NotFound(f"{outcome.error_location} names {len(hits)} matching elements")
    found = hits[0]
    if found not in texts or found.spec is None:
        raise NotFound(f"the error's locator {error_locator} is not the element at {file}")
    try:
        element = PageElement(name=found.name, locator=found.spec)
    except ValueError as exc:
        raise NotFound(f"{found.qualified}: {exc}") from exc
    old = OldElement(
        page=None,
        element=element,
        error_locator=error_locator,
        location=outcome.error_location or "",
        op=op,
        matcher=matcher,
        expected=expected,
        page_name=found.class_name,
    )
    return old, found


def _run(argv: Sequence[str], folder: Path, timeout_s: int) -> tuple[int, str]:
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(Path.home()), "NO_COLOR": "1"}
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv, no shell)
            list(argv), cwd=folder, env=env, capture_output=True, text=True,
            timeout=timeout_s, check=False,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return 124, f"{Path(argv[0]).name}: timed out after {timeout_s} s"
    return done.returncode, (done.stdout + done.stderr).replace(str(folder), "")


def repo_gate(folder: Path, files: Sequence[str], settings: EngineConfig) -> GateResult:
    """The repo's own checks on a patched copy: tsc over the project, eslint on the files."""
    bin_dir = folder / "node_modules" / ".bin"
    code, out = _run([str(bin_dir / "tsc"), "--noEmit", "-p", "."], folder, settings.gate_timeout_s)
    if code != 0:
        return GateResult(ok=False, stage="tsc", errors=out[:MAX_ERROR_CHARS])
    eslint = [str(bin_dir / "eslint"), "--max-warnings=0", *files]
    code, out = _run(eslint, folder, settings.gate_timeout_s)
    if code != 0:
        return GateResult(ok=False, stage="eslint", errors=out[:MAX_ERROR_CHARS])
    return GateResult(ok=True, stage="passed")
