"""Step 8 labelled failure set, recorded from real runs by scripts/record_failures.py (D37)."""

import json
from dataclasses import dataclass
from pathlib import Path

from agentic_qa.state import FailureCategory, GeneratedScript, Scenario, TestOutcome, TestPlan

ROOT = Path(__file__).parent
# Every recorded spec was written against ShopFlow v1: these are the pages the Automation
# Agent would have saved to <run>/snapshots/ (D45), recorded from v1 by Playwright MCP.
V1_PAGES = tuple(
    (ROOT.parent / "snapshots" / name).read_text(encoding="utf-8")
    for name in ("login.md", "inventory.md")
)


@dataclass(frozen=True)
class LabelledFailure:
    name: str
    label: FailureCategory  # the truth: for assertions only, NEVER in a prompt
    why: str
    folder: Path  # acts as the run folder: outcome.error_context is relative to it
    outcome: TestOutcome
    scenario: Scenario
    spec: str

    @property
    def scripts(self) -> tuple[GeneratedScript, ...]:
        return (GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=self.spec),)

    @property
    def old_pages(self) -> tuple[str, ...]:
        """The pages the spec was written from (all recorded specs: ShopFlow v1)."""
        return V1_PAGES

    @property
    def plan(self) -> TestPlan:
        return TestPlan(story_id="KAN-8", scenarios=(self.scenario,))


def load(name: str) -> LabelledFailure:
    folder = ROOT / name
    meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    return LabelledFailure(
        name=name,
        label=meta["label"],
        why=meta["why"],
        folder=folder,
        outcome=TestOutcome.model_validate_json((folder / "outcome.json").read_text("utf-8")),
        scenario=Scenario.model_validate(meta["scenario"]),
        spec=(folder / "spec.ts").read_text(encoding="utf-8"),
    )


def all_cases() -> list[LabelledFailure]:
    return [load(p.parent.name) for p in sorted(ROOT.glob("*/case.json"))]
