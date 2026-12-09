import shutil
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from agentic_qa.automation.gate import PASSED, GateResult
from agentic_qa.cli import (
    EXIT_BAD_PROMPT_VARS,
    EXIT_INTEGRATION,
    EXIT_NEEDS_CLARIFICATION,
    EXIT_NO_SCRIPTS,
    EXIT_NO_TEST_PLAN,
    EXIT_RUN_FAILED,
    EXIT_TARGET_NOT_READY,
    main,
    parse_prompt_vars,
)
from agentic_qa.config import SANDBOX_ROOT, Settings
from agentic_qa.execution.runner import RunOutput
from agentic_qa.integrations.sources import SourceText, make_source
from tests.data.generated_specs import GOOD_SC2, LOGIN_PAGE_DATA
from tests.fakes import (
    FakeBrowser,
    ToolCallingFake,
    diagnosis_call,
    draft_call,
    fake_model,
    final_turn,
    plan_call,
    recorded_report,
    script_call,
    tool_turn,
)

STORY = [
    "--story-id",
    "KAN-1",
    "--story",
    "As a standard user I can log in",
    "--reviewer",
    "qa",
    "--no-report",  # Step 12: the report has its own tests below
]
ARGS = ["--stub", *STORY]  # all agents stubbed: no model is built
FULL_PATH = "requirement → test_design → automation → approve_scripts → execution → evaluation"

DRAFT: dict[str, Any] = {
    "title": "Standard user logs in",
    "actors": ["standard user"],
    "acceptance_criteria": ["valid login, the Products page is shown"],
}
PLAN: dict[str, Any] = {
    "scenarios": [
        {
            "title": "Valid login shows Products",
            "kind": "positive",
            "criterion_ids": ["AC-1"],
            "steps": ["log in with valid credentials"],
            "expected": ["the Products page is shown"],
        }
    ]
}
NO_COVERAGE: dict[str, Any] = {"scenarios": [{**PLAN["scenarios"][0], "criterion_ids": ["AC-9"]}]}
# The fake browser shows only the login page: a login-only page object and spec.
SCRIPTS: dict[str, Any] = {
    "pages": [LOGIN_PAGE_DATA],
    "scripts": [{"scenario_id": "SC-1", "code": GOOD_SC2.replace("'SC-2: ", "'SC-1: ")}],
}
HEALTH = "http://127.0.0.1:8000/health"


def _automation_calls() -> list[Any]:
    """Explore (navigate, snapshot, done) + one write answer."""
    return [
        tool_turn("browser_navigate", {"url": "http://127.0.0.1:8000/login"}, "c1"),
        tool_turn("browser_snapshot", {}, "c2"),
        final_turn(),
        script_call(SCRIPTS),
    ]


BLOCKED: dict[str, Any] = {
    **DRAFT,
    "questions": [{"text": "How many failed attempts lock the account?", "blocking": True}],
}


def _passing_run(folder: Path, _settings: Settings) -> RunOutput:
    """The recorded report, SC-1 only (it passed): a green run."""
    report = recorded_report("one-pass-one-fail", folder)
    report["suites"] = [s for s in report["suites"] if s["file"].endswith("sc-1.spec.ts")]
    return RunOutput(exit_code=0, report=report, stderr_tail="", duration_ms=4000)


@pytest.fixture(autouse=True)
def _ready_target(
    monkeypatch: pytest.MonkeyPatch, sandbox_settings: Settings
) -> Iterator[respx.Router]:
    """Real-agent runs need ShopFlow up and the demo password set (D24). Pinned here: the
    health check answers 200 (respx), the browser is FakeBrowser, the gate passes."""
    monkeypatch.setenv("APP_DEMO_PASSWORD", "s3cret-demo")
    monkeypatch.setenv("APP_SANDBOX_DIR", str(sandbox_settings.sandbox_dir))
    monkeypatch.setattr("agentic_qa.cli.playwright_tools", FakeBrowser())
    monkeypatch.setattr("agentic_qa.cli.run_gate", lambda *_: PASSED)
    monkeypatch.setattr("agentic_qa.cli.run_playwright", _passing_run)  # real node, fake run
    with respx.mock(assert_all_called=False) as router:
        router.get(HEALTH).respond(200, json={"status": "ok"})
        yield router


def _answers(*replies: str) -> Callable[[str], str]:
    it = iter(replies)
    return lambda _prompt: next(it)


@pytest.fixture(autouse=True)
def _sandboxed_outputs(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Reports and the test repo of every CLI test: a throwaway sandbox folder (run folders
    go to sandbox_settings' folder, set by _ready_target)."""
    root = SANDBOX_ROOT / "pytest" / uuid.uuid4().hex[:12]
    monkeypatch.setenv("APP_REPORTS_DIR", str(root / "reports"))
    monkeypatch.setenv("APP_TEST_REPO_DIR", str(root / "test-repo"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(autouse=True)
def _not_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)  # pinned: never interactive


def _use_model(monkeypatch: pytest.MonkeyPatch, model: ToolCallingFake) -> list[Settings]:
    seen: list[Settings] = []

    def build(settings: Settings) -> ToolCallingFake:
        seen.append(settings)
        return model

    # patched where it is LOOKED UP (agentic_qa.cli), not where it is defined (agentic_qa.llm)
    monkeypatch.setattr("agentic_qa.cli.get_chat_model", build)
    return seen


def test_approve_runs_to_evaluation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.input", _answers("y"))
    assert main(ARGS) == 0
    out = capsys.readouterr().out
    assert '"kind": "approve_scripts"' in out
    assert out.strip().splitlines()[-2:] == [FULL_PATH, "SC-1 passed 1.2 s"]  # stub run


@pytest.mark.parametrize("reply", ["n", "", "yes", "Y please"])
def test_anything_but_y_rejects(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], reply: str
) -> None:
    monkeypatch.setattr("builtins.input", _answers(reply))
    assert main(ARGS) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == "requirement → test_design → automation → approve_scripts"


def test_story_id_required() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--story", "x"])
    assert exc.value.code == 2


def test_non_loopback_target_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_TARGET_BASE_URL", "https://example.com")
    with pytest.raises(ValueError, match="127.0.0.1"):
        main(ARGS)


# ---- real Requirement Agent wiring (model replaced by a scripted fake) ------------------


def test_real_agents_are_used_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = fake_model(draft_call(DRAFT), plan_call(PLAN), *_automation_calls())
    seen = _use_model(monkeypatch, model)
    monkeypatch.setattr("builtins.input", _answers("y"))

    args = [*STORY, "--prompt-var", "requirement.max_criteria=4"]
    assert main([*args, "--prompt-var", "test_design.max_scenarios=4"]) == 0
    assert len(seen) == 1 and len(model.calls) == 6  # one model: 1 + 1 + 3 explore + 1 write
    requirement_system, design_system = (call[0].content for call in model.calls[:2])
    assert isinstance(requirement_system, str) and isinstance(design_system, str)
    assert "at most 4 atomic" in " ".join(requirement_system.split())
    assert "never more than 4" in " ".join(design_system.split())
    out = capsys.readouterr().out
    assert '"scripts": [\n    "sc-1.spec.ts"\n  ]' in out  # the human approves real files
    lines = out.strip().splitlines()
    assert lines[-3] == FULL_PATH
    assert lines[-2].startswith("quality: criteria_coverage=")  # the real evaluation (Step 10)
    assert lines[-1].startswith("SC-1 passed ")  # one line per test of the real run


def test_failed_test_prints_the_error_and_artifacts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_run(folder: Path, _settings: Settings) -> RunOutput:
        report = recorded_report("one-pass-one-fail", folder)
        return RunOutput(exit_code=1, report=report, stderr_tail="", duration_ms=8000)

    monkeypatch.setattr("agentic_qa.cli.run_playwright", failing_run)
    diagnosis = diagnosis_call(
        {
            "category": "locator_issue",
            "root_cause": "The spec looks for a heading named Productz.",
            "evidence": ["getByRole('heading', { name: 'Productz' })"],  # quoted from the error
            "suggested_fix": "Use the heading name Products.",
            "confidence": 0.9,
        }
    )
    model = fake_model(draft_call(DRAFT), plan_call(PLAN), *_automation_calls(), diagnosis)
    _use_model(monkeypatch, model)
    # approve the scripts; the real failure analysis says locator_issue; the real healer
    # can't find a page-object element (this recorded spec has none): no patch, no 2nd gate
    monkeypatch.setattr("builtins.input", _answers("y"))

    assert main(STORY) == 0  # a failing TEST is a result (D28); Step 12 decides CI exit codes
    assert len(model.calls) == 7  # ... + one Failure Analysis call for the one failed test
    analysis_system = model.calls[-1][0].content
    assert isinstance(analysis_system, str) and "Failure Analysis Agent" in analysis_system
    out = capsys.readouterr().out
    assert "SC-2 failed" in out and "toBeVisible() failed" in out
    assert "artifacts: " in out and "/test-results" in out
    assert "failure_analysis → self_healing → evaluation" in out
    assert "not healed: SC-2 at locate: " in out


def test_a_run_without_results_exits_with_run_failed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken_run(folder: Path, _settings: Settings) -> RunOutput:
        report = recorded_report("server-did-not-start", folder)
        return RunOutput(exit_code=1, report=report, stderr_tail="", duration_ms=900)

    monkeypatch.setattr("agentic_qa.cli.run_playwright", broken_run)
    _use_model(monkeypatch, fake_model(draft_call(DRAFT), plan_call(PLAN), *_automation_calls()))
    monkeypatch.setattr("builtins.input", _answers("y"))

    assert main(STORY) == EXIT_RUN_FAILED
    assert "run failed: no test results: Error: Process from config.webServer" in (
        capsys.readouterr().err
    )


def test_failed_gate_exits_with_no_scripts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = GateResult(ok=False, stage="eslint", errors="no raw locators")
    monkeypatch.setattr("agentic_qa.cli.run_gate", lambda *_: failed)
    model = fake_model(
        draft_call(DRAFT), plan_call(PLAN), *_automation_calls(), script_call(SCRIPTS)
    )
    _use_model(monkeypatch, model)

    assert main(STORY) == EXIT_NO_SCRIPTS
    assert "no scripts: no gated scripts for KAN-1 after 2 attempts" in capsys.readouterr().err


def test_missing_demo_password_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("APP_DEMO_PASSWORD")
    seen = _use_model(monkeypatch, fake_model())
    assert main(STORY) == EXIT_TARGET_NOT_READY
    assert seen == []
    assert "APP_DEMO_PASSWORD is empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    "health", [httpx.Response(503), httpx.ConnectError("refused")], ids=["503", "down"]
)
def test_target_not_running_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _ready_target: respx.Router,
    health: httpx.Response | Exception,
) -> None:
    _ready_target.get(HEALTH).mock(
        side_effect=health if isinstance(health, Exception) else None,
        return_value=health if isinstance(health, httpx.Response) else None,
    )
    seen = _use_model(monkeypatch, fake_model())
    assert main(STORY) == EXIT_TARGET_NOT_READY
    assert seen == []
    assert f"ShopFlow is not running at {HEALTH}" in capsys.readouterr().err


def test_stub_runs_need_no_target(
    monkeypatch: pytest.MonkeyPatch, _ready_target: respx.Router
) -> None:
    monkeypatch.delenv("APP_DEMO_PASSWORD")
    monkeypatch.setattr("builtins.input", _answers("y"))
    assert main(ARGS) == 0
    assert not _ready_target.calls  # --stub never checks the target app


def test_incomplete_test_plan_exits_with_no_test_plan(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = fake_model(draft_call(DRAFT), plan_call(NO_COVERAGE), plan_call(NO_COVERAGE))
    _use_model(monkeypatch, model)

    assert main(STORY) == EXIT_NO_TEST_PLAN
    assert "no test plan: no valid test plan for KAN-1 after 2 attempts" in (
        capsys.readouterr().err
    )
    assert len(model.calls) == 3  # 1 requirement + 2 test design, then stop


@pytest.mark.parametrize(
    "item",
    [
        "requirement.max_criteria=99",  # not an allowed choice
        "requirement.tone=friendly",  # unknown variable
        "automation.max_criteria=4",  # unknown agent
        "test_design.max_scenarios=99",  # not an allowed choice
        "max_criteria=4",  # no agent prefix
        "requirement.max_criteria",  # no value
    ],
)
def test_bad_prompt_var_fails_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], item: str
) -> None:
    seen = _use_model(monkeypatch, fake_model())
    assert main([*STORY, "--prompt-var", item]) == EXIT_BAD_PROMPT_VARS
    assert seen == []  # never built, never called
    assert "error:" in capsys.readouterr().err


def test_parse_prompt_vars() -> None:
    assert parse_prompt_vars(
        ["requirement.max_criteria=12", "requirement.target_app_name=A=B"]
    ) == {"requirement": {"max_criteria": "12", "target_app_name": "A=B"}}


def test_blocking_question_is_asked_and_empty_answer_reasked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = fake_model(
        draft_call(BLOCKED), draft_call(DRAFT), plan_call(PLAN), *_automation_calls()
    )
    _use_model(monkeypatch, model)
    monkeypatch.setattr("builtins.input", _answers("", "3 attempts", "y"))  # "" is rejected

    assert main(STORY) == 0
    captured = capsys.readouterr()
    assert captured.out.count("Question 1/1: How many failed attempts") == 2  # asked again
    assert "invalid answer" in captured.err
    assert captured.out.strip().splitlines()[-3] == (
        "requirement → clarify_requirement → requirement → test_design → automation → "
        "approve_scripts → execution → evaluation"
    )
    rerun = model.calls[1][1].content
    assert isinstance(rerun, str) and "A: 3 attempts" in rerun


def test_still_blocked_exits_with_needs_clarification(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_model(monkeypatch, fake_model(draft_call(BLOCKED), draft_call(BLOCKED)))
    monkeypatch.setattr("builtins.input", _answers("no idea"))

    assert main(STORY) == EXIT_NEEDS_CLARIFICATION
    captured = capsys.readouterr()
    assert captured.out.strip().splitlines()[-1] == (
        "requirement → clarify_requirement → requirement"
    )
    assert "needs clarification: How many failed attempts" in captured.err


# ---- Step 11/12: story sources, approval policy, report ---------------------------------

WITH_REPORT = [a for a in ARGS if a != "--no-report"]


def test_the_report_is_written_into_the_run_folder(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _sandboxed_outputs: Path,
    sandbox_settings: Settings,
) -> None:
    monkeypatch.setattr("builtins.input", _answers("y"))
    assert main(WITH_REPORT) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("report: ") and line.endswith("report.md (+ report.html)")
    [md] = list(sandbox_settings.sandbox_dir.glob("*/report.md"))
    text = md.read_text()
    assert "## Results of run 1" in text and "| SC-1 | passed |" in text
    assert (md.parent / "report.html").read_text().startswith("<!DOCTYPE html>")
    assert (_sandboxed_outputs / "reports" / "history.jsonl").read_text().count("\n") == 1


def test_story_file_is_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    story = tmp_path / "story.md"
    story.write_text("As a standard user I can log in")
    monkeypatch.setattr("builtins.input", _answers("y"))
    args = ["--stub", "--story-id", "KAN-1", "--story-file", str(story), "--no-report"]
    assert main(args) == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["--story-id", "K-1"],  # no source at all
        ["--story", "x"],  # no story id and no Jira key
        ["--jira", "KAN-1", *(arg for n in range(4) for arg in ("--confluence", str(n)))],
    ],
)
def test_story_source_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_remote_sources_need_real_agents(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--stub", "--jira", "KAN-1", "--no-report"]) == EXIT_INTEGRATION
    assert main(["--stub", "--story-id", "K", "--confluence", "1", "--no-report"]) == (
        EXIT_INTEGRATION
    )
    assert "need the real agents" in capsys.readouterr().err


def test_sources_are_combined_into_one_story(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Jira + a Confluence page + a file: one <source> block each, Jira first; its key is
    the story id. The servers are faked at the CLI's seams (no process, no network)."""
    model = fake_model(draft_call(DRAFT), plan_call(PLAN), *_automation_calls())
    _use_model(monkeypatch, model)
    monkeypatch.setattr("builtins.input", _answers("y"))
    pages: list[list[str]] = []

    async def jira(_s: Settings, key: str) -> str:
        return f"Login\n\nStory of {key}"

    async def confluence(_s: Settings, refs: list[str]) -> list[SourceText]:
        pages.append(list(refs))
        return [make_source("confluence", "123", "The error says Locked.", "Login spec")]

    monkeypatch.setattr("agentic_qa.cli.read_jira_story", jira)
    monkeypatch.setattr("agentic_qa.cli.read_confluence_pages", confluence)
    notes = tmp_path / "notes.md"
    notes.write_text("Only standard_user.")
    args = ["--jira", "KAN-7", "--confluence", "123", "--story-file", str(notes), "--no-report"]
    assert main(args) == 0

    assert pages == [["123"]]
    shown = model.calls[0][1].content
    assert isinstance(shown, str) and shown.startswith("Story id: KAN-7")
    order = [
        shown.index('<source kind="jira" ref="KAN-7">'),
        shown.index('<source kind="confluence" ref="123">\nTitle: Login spec'),
        shown.index('<source kind="file" ref="notes.md">'),
    ]
    assert order == sorted(order)


def test_confluence_without_settings_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _use_model(monkeypatch, fake_model())
    assert main([*STORY, "--confluence", "123"]) == EXIT_INTEGRATION
    assert seen == []
    assert "APP_CONFLUENCE_URL" in capsys.readouterr().err


def test_file_defects_without_jira_settings_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _use_model(monkeypatch, fake_model())
    assert main([*STORY, "--file-defects"]) == EXIT_INTEGRATION
    assert seen == []
    assert "APP_JIRA_URL" in capsys.readouterr().err


def test_policy_scripts_approves_scripts_only(capsys: pytest.CaptureFixture[str]) -> None:
    def no_input(_prompt: str) -> str:
        raise AssertionError("a policy run must never ask")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.input", no_input)
        assert main([*ARGS, "--approve-policy", "scripts"]) == 0
    out = capsys.readouterr().out
    assert "approve_scripts: approved by policy scripts" in out
    assert FULL_PATH in out


def test_policy_reject_ends_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--approve-policy", "reject"]) == 0
    out = capsys.readouterr().out
    assert "approve_scripts: rejected by policy reject" in out
    assert "execution" not in out.splitlines()[-1]


def test_debug_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.globals import get_debug

    calls: list[bool] = []
    monkeypatch.setattr("agentic_qa.cli.enable_debug", lambda: calls.append(True))
    main(
        ["--stub", "--story-id", "S-1", "--story", "x", "--no-report", "--approve-policy", "reject"]
    )
    assert calls == [] and get_debug() is False
    main(
        [
            "--stub",
            "--story-id",
            "S-1",
            "--story",
            "x",
            "--no-report",
            "--approve-policy",
            "reject",
            "--debug",
        ]
    )
    assert calls == [True]


def test_enable_debug_keeps_http_loggers_quiet() -> None:
    import logging

    from langchain_core.globals import get_debug, set_debug

    from agentic_qa.cli import QUIET_LOGGERS, enable_debug

    try:
        enable_debug()
        assert get_debug() is True
        assert all(logging.getLogger(n).level == logging.INFO for n in QUIET_LOGGERS)
    finally:
        set_debug(False)
        logging.getLogger().setLevel(logging.WARNING)
