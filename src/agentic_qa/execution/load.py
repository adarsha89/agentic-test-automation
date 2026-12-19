"""Execute-only workflow (`agentic-qa --execute <run-id>`): reload an earlier run's tests.

The source is a run folder the writer made (automation/writer.py), so everything needed to
start at the execution node is on disk:

    <run>/sc-N.spec.ts          the specs           -> GeneratedScript (scenario id from the title)
    <run>/pages.json            the page models     -> GeneratedPage (code rendered again by code)
    <run>/pages/<name>.page.ts  checked: must equal the rendered page (never edited by hand)
    <run>/snapshots/NN.md       exploration pages   -> copied: failure analysis + healing need them
    <run>/plan.json             the test plan       -> optional (runs from before it was written)

Nothing here runs or approves anything: the CLI writes the selection into a NEW run folder,
runs the gate on it, and the graph asks a human (approve_scripts) before execution (D30).
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from agentic_qa.automation.pages import to_generated
from agentic_qa.automation.writer import run_dir
from agentic_qa.engine.config import EngineConfig
from agentic_qa.state import GeneratedPage, GeneratedScript, PageModel, TestPlan

_TITLE = re.compile(r"""\btest\s*\(\s*['"`](SC-\d+): """)
_SPEC_NAME = re.compile(r"^[a-z0-9-]+\.spec\.ts$")
PLAN_FILE = "plan.json"


class LoadError(ValueError):
    """The source run can't be executed as it is: the message says why."""


@dataclass(frozen=True)
class LoadedRun:
    source: str  # the source run id
    scripts: tuple[GeneratedScript, ...]
    pages: tuple[GeneratedPage, ...]
    snapshots: tuple[str, ...]
    plan: TestPlan | None


def _script(path: Path) -> GeneratedScript:
    code = path.read_text(encoding="utf-8")
    ids = _TITLE.findall(code)
    if len(ids) != 1:  # one test per scenario (gate rule): anything else was never approved
        raise LoadError(f"{path.name}: expected one test titled 'SC-N: …', found {len(ids)}")
    return GeneratedScript(path=path.name, scenario_ids=(ids[0],), code=code)


def _pages(folder: Path) -> tuple[GeneratedPage, ...]:
    source = folder / "pages.json"
    if not source.is_file():
        return ()
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
        models = [PageModel.model_validate(m) for m in raw]
    except (ValueError, ValidationError) as exc:
        raise LoadError(f"pages.json is not a list of page models: {exc}") from exc
    pages = tuple(to_generated(models))
    on_disk = sorted(f"pages/{p.name}" for p in (folder / "pages").glob("*.ts"))
    if on_disk != sorted(p.path for p in pages):
        raise LoadError(f"page objects on disk {on_disk} do not match pages.json")
    for page in pages:  # code renders page objects; a hand edit would be lost on the next heal
        if (folder / page.path).read_text(encoding="utf-8") != page.code:
            raise LoadError(f"{page.path} differs from pages.json: edit the model, not the code")
    return pages


def _plan(folder: Path) -> TestPlan | None:
    source = folder / PLAN_FILE
    if not source.is_file():
        return None
    try:
        return TestPlan.model_validate_json(source.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise LoadError(f"{PLAN_FILE}: {exc.errors()[0]['msg']}") from exc


def select(scripts: Sequence[GeneratedScript], tests: Sequence[str]) -> tuple[GeneratedScript, ...]:
    """tests: spec file names (sc-2.spec.ts) or scenario ids (SC-2, any case); empty = all."""
    if not tests:
        return tuple(scripts)
    chosen: list[GeneratedScript] = []
    for wanted in tests:
        match = [s for s in scripts if s.path == wanted or wanted.upper() in s.scenario_ids]
        if not match:
            known = ", ".join(f"{s.scenario_ids[0]} ({s.path})" for s in scripts)
            raise LoadError(f"no test {wanted!r} in this run; it has: {known}")
        chosen += [s for s in match if s not in chosen]
    return tuple(chosen)


def load_run(settings: EngineConfig, source: str, tests: Sequence[str] = ()) -> LoadedRun:
    """The source run's approved files, narrowed to `tests`. Raises LoadError."""
    try:
        folder = run_dir(settings, source)  # a run id inside the sandbox, nothing else
    except ValueError as exc:
        raise LoadError(str(exc)) from exc
    if not folder.is_dir():
        raise LoadError(f"no run folder {folder}")
    specs = sorted(p for p in folder.glob("*.spec.ts") if _SPEC_NAME.fullmatch(p.name))
    if not specs:
        raise LoadError(f"{folder} has no specs")
    scripts = select([_script(p) for p in specs], tests)
    snapshots = tuple(
        p.read_text(encoding="utf-8") for p in sorted((folder / "snapshots").glob("*.md"))
    )
    return LoadedRun(
        source=source,
        scripts=scripts,
        pages=_pages(folder),
        snapshots=snapshots,
        plan=_plan(folder),
    )
