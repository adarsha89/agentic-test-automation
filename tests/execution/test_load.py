"""--execute <run-id>: an earlier run folder becomes the workflow's starting state."""

from pathlib import Path

import pytest

from agentic_qa.automation.writer import run_dir, write_scripts, write_snapshots
from agentic_qa.config import Settings
from agentic_qa.execution.load import PLAN_FILE, LoadError, load_run, select
from agentic_qa.state import GeneratedScript, Scenario, TestPlan
from tests.data.generated_specs import GOOD_SC1, GOOD_SC2, PAGES

SCRIPTS = (
    GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=GOOD_SC1),
    GeneratedScript(path="sc-2.spec.ts", scenario_ids=("SC-2",), code=GOOD_SC2),
)
SOURCE = "a" * 32


def _source(settings: Settings, *, snapshots: tuple[str, ...] = ('- heading "Login"',)) -> Path:
    folder = run_dir(settings, SOURCE)
    write_scripts(folder, SCRIPTS, PAGES)
    write_snapshots(folder, snapshots)
    return folder


def test_a_run_folder_is_loaded_back_as_approved_bytes(sandbox_settings: Settings) -> None:
    _source(sandbox_settings)
    loaded = load_run(sandbox_settings, SOURCE)
    assert loaded.scripts == SCRIPTS  # same path, scenario id and bytes
    assert loaded.pages == PAGES  # re-rendered from pages.json = the files on disk
    assert loaded.snapshots == ('- heading "Login"',)
    assert loaded.plan is None  # runs from before plan.json was written


def test_the_plan_is_loaded_when_the_report_wrote_it(sandbox_settings: Settings) -> None:
    folder = _source(sandbox_settings)
    plan = TestPlan(
        story_id="KAN-1",
        scenarios=(
            Scenario(
                id="SC-1",
                title="t",
                kind="positive",
                criterion_ids=("AC-1",),
                steps=("s",),
                expected=("e",),
            ),
        ),
    )
    (folder / PLAN_FILE).write_text(plan.model_dump_json(), encoding="utf-8")
    assert load_run(sandbox_settings, SOURCE).plan == plan


@pytest.mark.parametrize(
    ("tests", "paths"),
    [
        ([], ["sc-1.spec.ts", "sc-2.spec.ts"]),
        (["SC-2"], ["sc-2.spec.ts"]),
        (["sc-2"], ["sc-2.spec.ts"]),  # scenario ids in any case
        (["sc-1.spec.ts", "SC-1"], ["sc-1.spec.ts"]),  # no duplicates
        (["SC-2", "sc-1.spec.ts"], ["sc-2.spec.ts", "sc-1.spec.ts"]),  # in the order asked
    ],
)
def test_select(tests: list[str], paths: list[str]) -> None:
    assert [s.path for s in select(SCRIPTS, tests)] == paths


def test_an_unknown_test_names_the_ones_there_are() -> None:
    with pytest.raises(LoadError, match=r"no test 'SC-9'.*SC-1 \(sc-1.spec.ts\)"):
        select(SCRIPTS, ["SC-9"])


@pytest.mark.parametrize("source", ["../etc", "A" * 3, ""])
def test_the_source_must_be_a_run_id_in_the_sandbox(
    sandbox_settings: Settings, source: str
) -> None:
    with pytest.raises(LoadError):
        load_run(sandbox_settings, source)


def test_a_missing_run_folder(sandbox_settings: Settings) -> None:
    with pytest.raises(LoadError, match="no run folder"):
        load_run(sandbox_settings, SOURCE)


def test_a_hand_edited_page_object_is_refused(sandbox_settings: Settings) -> None:
    folder = _source(sandbox_settings)
    page = folder / PAGES[0].path
    page.write_text(page.read_text(encoding="utf-8") + "// edited\n", encoding="utf-8")
    with pytest.raises(LoadError, match="differs from pages.json"):
        load_run(sandbox_settings, SOURCE)


def test_a_spec_with_two_tests_is_refused(sandbox_settings: Settings) -> None:
    folder = _source(sandbox_settings)
    (folder / "sc-1.spec.ts").write_text(GOOD_SC1 + GOOD_SC2, encoding="utf-8")
    with pytest.raises(LoadError, match="expected one test"):
        load_run(sandbox_settings, SOURCE)


def test_a_broken_pages_json_is_refused(sandbox_settings: Settings) -> None:
    folder = _source(sandbox_settings)
    (folder / "pages.json").write_text("[{}]", encoding="utf-8")
    with pytest.raises(LoadError, match="pages.json"):
        load_run(sandbox_settings, SOURCE)
