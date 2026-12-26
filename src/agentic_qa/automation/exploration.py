"""What the exploration subgraph leaves in the run folder for the write step.

    <run>/locators.json        the locators Playwright generated (automation/locators.py)
    <run>/explored_pages.json  per scenario: every page snapshot, oldest first, and the browser
                               calls (what the pages answered to a check)
    <run>/test_cases.md        the drafted test cases, for people to read

The test cases themselves are in the workflow state. The snapshots are not: they are large, and
a checkpoint is written after every node. Page content is data, never code that runs.
"""

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from agentic_qa.automation.locators import LOCATORS_FILE, copy_locators
from agentic_qa.automation.pages import snapshot_path
from agentic_qa.state import ToolCall

EXPLORED_PAGES_FILE = "explored_pages.json"
TEST_CASES_FILE = "test_cases.md"


class Exploration(BaseModel):
    """What exploring one scenario showed."""

    snapshots: list[str] = []
    calls: list[ToolCall] = []


_FILE = TypeAdapter(dict[str, Exploration])  # scenario id -> what it showed, in the plan's order


def _write(folder: Path, explored: Mapping[str, Exploration]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / EXPLORED_PAGES_FILE).write_bytes(_FILE.dump_json(dict(explored), indent=2))


def save_exploration(folder: Path, explored: Mapping[str, Exploration], report: str) -> None:
    _write(folder, explored)
    (folder / TEST_CASES_FILE).write_text(report, encoding="utf-8")


def load_exploration(folder: Path) -> dict[str, Exploration]:
    """Empty when the subgraph has not explored in this run folder."""
    path = folder / EXPLORED_PAGES_FILE
    return _FILE.validate_json(path.read_bytes()) if path.is_file() else {}


def load_snapshots(folder: Path) -> list[str]:
    """Of every scenario, one after the other."""
    return [s for e in load_exploration(folder).values() for s in e.snapshots]


def copy_for_scenario(run: Path, worker: Path, scenario_id: str) -> list[ToolCall]:
    """Give one writer what its own scenario showed: its pages in the state it saw them, and the
    locators of those pages. All of it when exploring that scenario opened no page. Returns the
    browser calls that go with it."""
    explored = load_exploration(run)
    own = explored.get(scenario_id)
    chosen = {scenario_id: own} if own is not None and own.snapshots else explored
    _write(worker, chosen)
    paths = {snapshot_path(s) for e in chosen.values() for s in e.snapshots}
    copy_locators(run / LOCATORS_FILE, worker / LOCATORS_FILE, {p for p in paths if p})
    return [c for e in chosen.values() for c in e.calls]
