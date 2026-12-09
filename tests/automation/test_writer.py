"""Sandboxed writer: real files in a throwaway folder inside sandbox/, nothing else."""

import json
from pathlib import Path

import pytest

from agentic_qa.automation.writer import (
    SandboxError,
    discard,
    run_dir,
    write_scripts,
    write_snapshots,
)
from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.state import GeneratedPage, GeneratedScript
from tests.data.generated_specs import PAGE_MODELS, PAGES


def _script(path: str = "sc-1.spec.ts", code: str = "// one\n") -> GeneratedScript:
    return GeneratedScript(path=path, scenario_ids=("SC-1",), code=code)


@pytest.mark.parametrize("run_id", ["../x", "a/b", "", "UPPER", "with space", "x" * 65, "."])
def test_unsafe_run_ids_are_rejected(sandbox_settings: Settings, run_id: str) -> None:
    with pytest.raises(SandboxError, match="unsafe run id"):
        run_dir(sandbox_settings, run_id)


def test_run_dir_is_a_direct_child_of_the_sandbox(sandbox_settings: Settings) -> None:
    assert run_dir(sandbox_settings, "abc-123") == sandbox_settings.sandbox_dir / "abc-123"


def test_writes_specs_and_code_owned_support_files(sandbox_settings: Settings) -> None:
    folder = run_dir(sandbox_settings, "run1")
    written = write_scripts(folder, [_script(), _script("sc-2.spec.ts", "// two\n")])

    assert [p.name for p in written] == ["sc-1.spec.ts", "sc-2.spec.ts"]
    assert (folder / "sc-2.spec.ts").read_text() == "// two\n"
    fixtures = (folder / "fixtures.ts").read_text()
    assert fixtures.startswith("export { expect, test } from '")
    target = (folder / fixtures.split("'")[1]).resolve()  # the import resolves to e2e/fixtures
    assert target == (PROJECT_ROOT / "e2e" / "fixtures").resolve()
    tsconfig = json.loads((folder / "tsconfig.json").read_text())
    assert (folder / tsconfig["extends"]).resolve() == PROJECT_ROOT / "tsconfig.json"
    assert tsconfig["include"] == ["./*.ts", "./pages/*.ts"]  # this run only
    assert json.loads((folder / "pages.json").read_text()) == []


def test_writes_page_objects_pages_json_and_page_fixtures(sandbox_settings: Settings) -> None:
    folder = run_dir(sandbox_settings, "run1")
    write_scripts(folder, [_script()], PAGES)

    assert sorted(p.name for p in (folder / "pages").iterdir()) == [
        "login.page.ts",
        "products.page.ts",
    ]
    assert (folder / "pages" / "login.page.ts").read_text() == PAGES[0].code
    stored = json.loads((folder / "pages.json").read_text())
    assert [p["name"] for p in stored] == [m.name for m in PAGE_MODELS]
    fixtures = (folder / "fixtures.ts").read_text()
    assert "loginPage: async ({ page }, use) => {" in fixtures
    source = fixtures.split("from '", 1)[1].split("'", 1)[0]
    assert (folder / source).resolve() == (PROJECT_ROOT / "e2e" / "fixtures").resolve()


def test_a_retry_removes_page_objects_of_the_previous_attempt(sandbox_settings: Settings) -> None:
    folder = run_dir(sandbox_settings, "run1")
    write_scripts(folder, [_script()], PAGES)
    write_scripts(folder, [_script()], PAGES[:1])
    assert [p.name for p in (folder / "pages").iterdir()] == ["login.page.ts"]


def test_a_page_path_outside_pages_is_refused(sandbox_settings: Settings) -> None:
    bad = GeneratedPage.model_construct(path="../escape.page.ts", model=PAGE_MODELS[0], code="")
    folder = run_dir(sandbox_settings, "run1")
    with pytest.raises(SandboxError, match="escapes"):
        write_scripts(folder, [_script()], [bad])
    assert not (folder.parent / "escape.page.ts").exists()


def test_a_retry_replaces_the_previous_specs(sandbox_settings: Settings) -> None:
    folder = run_dir(sandbox_settings, "run1")
    write_scripts(folder, [_script(), _script("sc-2.spec.ts")])
    write_scripts(folder, [_script(code="// retry\n")])
    assert sorted(p.name for p in folder.glob("*.spec.ts")) == ["sc-1.spec.ts"]
    assert (folder / "sc-1.spec.ts").read_text() == "// retry\n"


def test_a_path_outside_the_folder_is_refused(sandbox_settings: Settings) -> None:
    # GeneratedScript's pattern already forbids it; model_construct skips validation to
    # prove the writer checks again (defence in depth).
    bad = GeneratedScript.model_construct(path="../escape.spec.ts", scenario_ids=("SC-1",), code="")
    folder = run_dir(sandbox_settings, "run1")
    with pytest.raises(SandboxError, match="escapes"):
        write_scripts(folder, [bad])
    assert not (folder.parent / "escape.spec.ts").exists()


def test_discard_removes_the_run(sandbox_settings: Settings) -> None:
    folder = run_dir(sandbox_settings, "run1")
    write_scripts(folder, [_script()])
    discard(folder)
    assert not folder.exists()
    discard(folder)  # idempotent


def test_sandbox_root_must_stay_inside_sandbox(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inside"):
        Settings(sandbox_dir=tmp_path)


def test_snapshots_are_saved_numbered_and_replaced(sandbox_settings: Settings) -> None:
    folder = run_dir(sandbox_settings, "run1")
    write_snapshots(folder, ["a", "b"])
    write_snapshots(folder, ["c"])
    assert [(p.name, p.read_text()) for p in sorted((folder / "snapshots").iterdir())] == [
        ("01.md", "c")
    ]
