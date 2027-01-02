"""Runner: approval check on real files; the subprocess itself is patched (no Node here)."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pytest_mock import MockerFixture

from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.execution.runner import (
    BIN,
    ApprovalMismatch,
    run_playwright,
    verify_approved,
)
from agentic_qa.state import GeneratedScript
from tests.data.generated_specs import GOOD_SC1, GOOD_SC2, PAGES
from tests.fakes import recorded_report

SCRIPTS = (
    GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=GOOD_SC1),
    GeneratedScript(path="sc-2.spec.ts", scenario_ids=("SC-2",), code=GOOD_SC2),
)


@pytest.fixture
def folder(sandbox_settings: Settings) -> Path:
    path = run_dir(sandbox_settings, "run-1")
    write_scripts(path, SCRIPTS, PAGES)
    return path


# ---- D30: only the approved bytes run ---------------------------------------------------


def test_the_approved_files_pass(folder: Path) -> None:
    verify_approved(folder, SCRIPTS, PAGES)


def test_a_changed_page_object_is_refused(folder: Path) -> None:
    page = folder / "pages" / "login.page.ts"
    page.write_text(page.read_text().replace("'Login'", "'Sign in'"))
    with pytest.raises(ApprovalMismatch, match="pages/login.page.ts changed after approval"):
        verify_approved(folder, SCRIPTS, PAGES)


def test_an_unapproved_page_object_is_refused(folder: Path) -> None:
    with pytest.raises(ApprovalMismatch, match="page objects on disk"):
        verify_approved(folder, SCRIPTS, PAGES[:1])


def test_a_changed_byte_is_refused(folder: Path) -> None:
    (folder / "sc-2.spec.ts").write_text(GOOD_SC2.replace("wrong", "Wrong"))
    with pytest.raises(ApprovalMismatch, match="sc-2.spec.ts changed after approval"):
        verify_approved(folder, SCRIPTS, PAGES)


def test_an_extra_spec_is_refused(folder: Path) -> None:
    (folder / "sc-9.spec.ts").write_text("// sneaked in")
    with pytest.raises(ApprovalMismatch, match="not the approved"):
        verify_approved(folder, SCRIPTS, PAGES)


def test_a_missing_spec_is_refused(folder: Path) -> None:
    (folder / "sc-1.spec.ts").unlink()
    with pytest.raises(ApprovalMismatch, match="not the approved"):
        verify_approved(folder, SCRIPTS, PAGES)


# ---- the subprocess call ----------------------------------------------------------------


@pytest.fixture
def fake_run(mocker: MockerFixture, folder: Path) -> Any:
    """subprocess.run that writes the recorded report where the runner asked for it."""
    mocker.patch("agentic_qa.execution.runner.free_port", return_value=8199)

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        report_file = Path(kwargs["env"]["PLAYWRIGHT_JSON_OUTPUT_FILE"])
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(recorded_report("one-pass-one-fail", folder)))
        html = Path(kwargs["env"]["PLAYWRIGHT_HTML_OUTPUT_DIR"])
        html.mkdir()  # fails if an earlier one is still there
        (html / "index.html").write_text("this run")
        return subprocess.CompletedProcess(argv, 1, "", f"1 failed {PROJECT_ROOT}/x\n")

    return mocker.patch("agentic_qa.execution.runner.subprocess.run", side_effect=run)


def test_runs_this_folder_with_a_minimal_env(
    fake_run: Any, folder: Path, sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "leak")
    monkeypatch.setenv("SHOPFLOW_BUGS", "tax_rounding")
    settings = sandbox_settings.model_copy(update={"target_bugs": "tax_rounding"})

    out = run_playwright(folder, settings)

    (argv,), kwargs = fake_run.call_args
    assert argv == [
        str(BIN / "playwright"),
        "test",
        "--project=generated",
        "--reporter=json,html",
        f"--output={folder / 'test-results'}",
    ]
    assert kwargs["cwd"] == PROJECT_ROOT and kwargs["timeout"] == settings.execution_timeout_s
    assert "shell" not in kwargs
    env = kwargs["env"]
    assert env["E2E_GENERATED_DIR"] == str(folder) and env["E2E_PORT"] == "8199"
    assert env["E2E_SHOPFLOW_BUGS"] == "tax_rounding"  # from settings, on purpose
    assert env["E2E_SHOPFLOW_UI_VARIANT"] == "v1"
    assert env["E2E_DEMO_PASSWORD"] == "s3cret-demo"  # what ShopFlow is started with
    assert json.loads(env["E2E_CREDENTIALS"])["locked"]["username"] == "locked_out_user"
    assert not {"OPENAI_API_KEY", "SHOPFLOW_BUGS"} & env.keys()  # nothing else from the shell
    assert out.exit_code == 1 and out.report is not None
    assert str(PROJECT_ROOT) not in out.stderr_tail
    run_playwright(folder, settings)  # again, as after a repair: only the last report is kept
    assert (folder / "test-results/html-report/index.html").read_text() == "this run"
    assert not (folder / "playwright-report").exists()


def test_an_old_report_is_never_read(
    mocker: MockerFixture, folder: Path, sandbox_settings: Settings
) -> None:
    old = folder / "test-results" / "report.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"suites": []}')
    (old.parent / "html-report").mkdir()
    mocker.patch("agentic_qa.execution.runner.free_port", return_value=8199)
    mocker.patch(
        "agentic_qa.execution.runner.subprocess.run",
        return_value=subprocess.CompletedProcess([], 1, "", "crashed"),
    )
    out = run_playwright(folder, sandbox_settings)
    assert out.report is None and out.stderr_tail == "crashed"
    assert not (old.parent / "html-report").exists()


def test_a_hung_run_times_out(
    mocker: MockerFixture, folder: Path, sandbox_settings: Settings
) -> None:
    mocker.patch("agentic_qa.execution.runner.free_port", return_value=8199)
    mocker.patch(
        "agentic_qa.execution.runner.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="playwright", timeout=600),
    )
    out = run_playwright(folder, sandbox_settings)
    assert (out.exit_code, out.report) == (124, None)
    assert out.stderr_tail == "timed out after 600 s"
