import shutil
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from ai_qe_core.prompts import RenderedPrompt

from agentic_qa.agents.automation import Explored, Explorer
from agentic_qa.automation.gate import PASSED, GateResult
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.cli import (
    EXIT_BAD_PROMPT_VARS,
    EXIT_INTEGRATION,
    EXIT_NEEDS_CLARIFICATION,
    EXIT_NO_CHANGE_PLAN,
    EXIT_NO_SCRIPTS,
    EXIT_NO_TEST_PLAN,
    EXIT_RUN_FAILED,
    EXIT_TARGET_NOT_READY,
    debug_command,
    decide,
    main,
    parse_prompt_vars,
)
from agentic_qa.config import MODEL_AGENTS, PROJECT_ROOT, SANDBOX_ROOT, Settings
from agentic_qa.execution.runner import RunOutput
from agentic_qa.integrations.sources import SourceText, make_source
from agentic_qa.state import GeneratedScript, TestPlan
from tests.data.generated_specs import GOOD_SC1, GOOD_SC2, LOGIN_PAGE_DATA, PAGES, hosted_draft
from tests.fakes import (
    LOGIN_PAGE,
    FakeBrowser,
    ToolCallingFake,
    diagnosis_call,
    draft_call,
    fake_model,
    final_turn,
    plan_call,
    recorded_report,
    script_call,
    structured_call,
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
            "relative_priority": 1,
            "criterion_ids": ["AC-1"],
            "steps": ["log in with valid credentials"],
            "expected": ["the Products page is shown"],
        }
    ]
}
NO_COVERAGE: dict[str, Any] = {"scenarios": [{**PLAN["scenarios"][0], "criterion_ids": ["AC-9"]}]}
# The fake browser shows only the login page: a login-only page object and spec. SC-1 is a valid
# login, so not with the made-up password of GOOD_SC2.
LOGIN_SPEC = (
    GOOD_SC2.replace("'SC-2: ", "'SC-1: ")
    .replace("'not-the-password'", "credentials.standard.password")
    .replace("loginPage })", "loginPage, credentials })")
)
SCRIPTS: dict[str, Any] = {
    "pages": [LOGIN_PAGE_DATA],
    "scripts": [{"scenario_id": "SC-1", "code": LOGIN_SPEC}],
}
START = "http://127.0.0.1:8000/login"


def _automation_calls(*, hosted: bool = False) -> list[Any]:
    """Explore (navigate, snapshot, done) + one write answer (hosted: the hosted format)."""
    return [
        tool_turn("browser_navigate", {"url": "http://127.0.0.1:8000/login"}, "c1"),
        tool_turn("browser_snapshot", {}, "c2"),
        final_turn(),
        script_call(hosted_draft(SCRIPTS) if hosted else SCRIPTS),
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
    monkeypatch.setenv("APP_TARGET_THROWAWAY", "true")
    monkeypatch.setenv(
        "APP_TARGET_USERS",
        '[{"name":"standard","username":"standard_user","password":"s3cret-demo"}]',
    )
    monkeypatch.setenv("APP_SANDBOX_DIR", str(sandbox_settings.sandbox_dir))
    monkeypatch.setenv("APP_SNAPSHOTS_DIR", str(sandbox_settings.snapshots_dir))
    monkeypatch.setenv("APP_REPO_RUNS_DIR", str(sandbox_settings.repo_runs_dir))
    monkeypatch.setattr("agentic_qa.cli.playwright_tools", FakeBrowser())
    monkeypatch.setattr("agentic_qa.cli.run_gate", lambda *_: PASSED)
    monkeypatch.setattr("agentic_qa.cli.run_playwright", _passing_run)  # real node, fake run
    with respx.mock(assert_all_called=False) as router:
        router.get(START).respond(200, json={"status": "ok"})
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


def _use_model(monkeypatch: pytest.MonkeyPatch, model: ToolCallingFake) -> list[str]:
    """Every agent gets `model`; returns the agents a model was built for."""
    seen: list[str] = []

    def build(settings: Settings, agent: str, *, tools: bool = False) -> ToolCallingFake:
        if not tools:  # the explore step's own model (tools=True) is the same agent's
            seen.append(agent)
        return model

    # patched where it is LOOKED UP (agentic_qa.cli), not where it is defined (agentic_qa.llm)
    monkeypatch.setattr("agentic_qa.cli.get_chat_model", build)
    return seen


def test_approve_runs_to_evaluation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    monkeypatch.setattr("builtins.input", answer)
    assert main(ARGS) == 0
    out = capsys.readouterr().out
    assert '"kind": "approve_scripts"' in out
    assert prompts == ["Approve: run the generated tests? [y/N] "]
    # the action comes after the details, right above the question
    assert out.index("--debug") < out.index("Approval needed: run the generated tests")
    assert "To debug these tests before approving" in out
    assert "npx playwright test --project=generated --debug" in out
    assert out.strip().splitlines()[-2:] == [FULL_PATH, "SC-1 passed 1.2 s"]  # stub run


def test_debug_command_points_at_the_run_folder(sandbox_settings: Settings) -> None:
    text = debug_command(sandbox_settings, "run-abc")
    folder = (sandbox_settings.sandbox_dir / "run-abc").resolve().relative_to(PROJECT_ROOT)
    assert f"run from {PROJECT_ROOT}:" in text
    assert f"  E2E_GENERATED_DIR={folder} \\\n" in text
    assert text.endswith("    npx playwright test --project=generated --debug")
    assert "E2E_SHOPFLOW" not in text  # the default app: nothing else to set


def test_debug_command_sets_the_same_app_switches_as_the_run(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(
        update={"target_bugs": "tax_rounding", "target_ui_variant": "v2"}
    )
    text = debug_command(settings, "run-abc")
    assert "E2E_SHOPFLOW_BUGS=tax_rounding E2E_SHOPFLOW_UI_VARIANT=v2 \\\n" in text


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
    assert seen == list(MODEL_AGENTS)  # one model per agent (here: the same fake)
    assert len(model.calls) == 6  # 1 + 1 + 3 explore + 1 write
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


def test_use_ollama_model_runs_automation_on_the_hosted_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("USE_OLLAMA_MODEL", "true")
    monkeypatch.setenv("APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA_IS_USED", "qwen2.5:14b-instruct")
    model = fake_model(draft_call(DRAFT), plan_call(PLAN), *_automation_calls(hosted=True))
    _use_model(monkeypatch, model)
    monkeypatch.setattr("builtins.input", _answers("y"))

    assert main([*STORY, "--prompt-var", "test_design.max_scenarios=4"]) == 0
    design_system, write_system = model.calls[1][0].content, model.calls[-1][0].content
    assert isinstance(design_system, str) and isinstance(write_system, str)
    # test design runs on Ollama: the Ollama prompt; automation is hosted: the hosted one
    assert "never more than 4" in " ".join(design_system.split())
    assert '"strategy": "role"' in " ".join(write_system.split())
    assert "Always list page first" not in write_system
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("SC-1 passed ")


@pytest.mark.parametrize("switch", ["true", "false"])
def test_the_claude_cli_explores_only_when_the_switch_is_on(
    monkeypatch: pytest.MonkeyPatch, switch: str
) -> None:
    monkeypatch.setenv("USE_CLAUDE_CLI_MODEL", switch)
    browser = FakeBrowser()
    explored: list[tuple[str, str]] = []
    monkeypatch.setattr("agentic_qa.cli.playwright_tools", browser)

    def make(settings: Settings, prompt: RenderedPrompt) -> Explorer:
        async def explore(plan: TestPlan) -> Explored:
            explored.append((plan.story_id, prompt.version_id))
            return [LOGIN_PAGE], [], [], None

        return explore

    monkeypatch.setattr("agentic_qa.cli.make_cli_explorer", make)
    turns = _automation_calls()
    on = switch == "true"
    _use_model(
        monkeypatch, fake_model(draft_call(DRAFT), plan_call(PLAN), *(turns[-1:] if on else turns))
    )
    monkeypatch.setattr("builtins.input", _answers("y"))

    assert main([*STORY, "--prompt-var", "test_design.max_scenarios=4"]) == 0
    assert (len(explored), browser.opened) == ((1, 0) if on else (0, 1))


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
    # can't find a page-object element (this recorded spec has none): no patch, no heal gate;
    # "Review the failed run": try a repair, then (none found) an empty answer goes on
    monkeypatch.setattr("builtins.input", _answers("y", "h", ""))

    assert main(STORY) == 0  # a failing TEST is a result (D28); Step 12 decides CI exit codes
    assert len(model.calls) == 7  # ... + one Failure Analysis call for the one failed test
    analysis_system = model.calls[-1][0].content
    assert isinstance(analysis_system, str) and "Failure Analysis Agent" in analysis_system
    out = capsys.readouterr().out
    assert "SC-2 failed" in out and "toBeVisible() failed" in out
    assert "artifacts: " in out and "/test-results" in out
    assert "failure_analysis → review_failures → self_healing → review_failures → evaluation" in out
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


def test_missing_test_users_stop_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("APP_TARGET_USERS")
    seen = _use_model(monkeypatch, fake_model())
    assert main(STORY) == EXIT_TARGET_NOT_READY
    assert seen == []
    assert "needs APP_TARGET_USERS" in capsys.readouterr().err


@pytest.mark.parametrize(
    "health", [httpx.Response(503), httpx.ConnectError("refused")], ids=["503", "down"]
)
def test_target_not_running_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _ready_target: respx.Router,
    health: httpx.Response | Exception,
) -> None:
    _ready_target.get(START).mock(
        side_effect=health if isinstance(health, Exception) else None,
        return_value=health if isinstance(health, httpx.Response) else None,
    )
    seen = _use_model(monkeypatch, fake_model())
    assert main(STORY) == EXIT_TARGET_NOT_READY
    assert seen == []
    assert START in capsys.readouterr().err


def test_stub_runs_need_no_target(
    monkeypatch: pytest.MonkeyPatch, _ready_target: respx.Router
) -> None:
    monkeypatch.delenv("APP_TARGET_USERS")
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
    # P13-6: say that the rounds ran out, or it looks like the gate was skipped
    assert "all 1 of 1 clarification rounds were used" in captured.err
    assert "  - How many failed attempts lock the account?" in captured.err
    assert "Add the answers to the story and run again." in captured.err


def test_still_blocked_message_when_clarification_is_off() -> None:
    from agentic_qa.cli import still_blocked_message

    text = still_blocked_message(["Q?"], 0, 0)
    assert "clarification is off (APP_MAX_CLARIFICATION_ROUNDS=0)" in text
    assert "  - Q?" in text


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
    line, short = capsys.readouterr().out.strip().splitlines()[-2:]
    assert line.startswith("report: ") and line.endswith("report.md (+ report.html)")
    assert short.startswith("run report: ") and short.endswith("(+ run-report.html)")
    [md] = list(sandbox_settings.sandbox_dir.glob("*/report.md"))
    brief = (md.parent / "run-report.md").read_text()
    assert "## Were bugs drafted?" in brief and "## Was a draft pull request created?" in brief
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

    async def jira(_s: Settings, key: str) -> SourceText:
        return make_source("jira", key, f"Login\n\nStory of {key}", updated="2026-12-01 10:00 IST")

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
        shown.index('<source kind="jira" ref="KAN-7" updated="2026-12-01">'),
        shown.index('<source kind="confluence" ref="123">\nTitle: Login spec'),
        shown.index('<source kind="file" ref="notes.md" '),  # + the file's dates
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


def test_a_broken_knowledge_base_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    seen = _use_model(monkeypatch, fake_model())
    monkeypatch.setenv("APP_KNOWLEDGE_BACKEND", "chroma")
    monkeypatch.setenv("APP_KNOWLEDGE_CHROMA_DIR", str(tmp_path / "missing"))
    assert main([*STORY]) == EXIT_INTEGRATION
    assert seen == []
    assert "knowledge base: app_knowledge: no Chroma index" in capsys.readouterr().err


# ---- --automation-repo: clone + index + change plan before the Automation Agent -----------

REPO_URL = "https://github.com/adarsha89/team-tests.git"
CHANGE_PLAN_ANSWER: dict[str, Any] = {
    "items": [
        {
            "action": "reuse",
            "kind": "page_object",
            "path": "pages/login.page.ts",
            "symbol": "LoginPage",
            "scenario_ids": ["SC-1"],
            "reason": "the repo's LoginPage has the login form",
        },
        {
            "action": "extend",
            "kind": "spec",
            "path": "tests/login.spec.ts",
            "symbol": "Login > valid login shows products",
            "scenario_ids": ["SC-1"],
            "reason": "the login spec already covers this",
        },
    ],
    "conventions": "Page objects extend BasePage; tests import test from ../fixtures.",
}


def _repo_files_answer(root: Path) -> dict[str, Any]:
    """repo_write: the repo's login spec, extended with one test (everything kept)."""
    spec = (root / "tests" / "login.spec.ts").read_text(encoding="utf-8")
    head, _, _ = spec.rstrip().rpartition("});")
    added = (
        "\n  test('SC-1: wrong password keeps you on login', { tag: ['@regression', '@KAN-1'] }, "
        "async ({ page, loginPage, demoUser }) => {\n"
        "    await loginPage.open();\n"
        "    await loginPage.login(demoUser, 'not-the-password');\n"
        "    await expect(page).toHaveURL(/login/);\n"
        "  });\n"
    )
    return {
        "files": [{"path": "tests/login.spec.ts", "content": head + added + "});\n"}],
        "notes": "One test added to the Login group.",
    }


def _fake_repo(
    monkeypatch: pytest.MonkeyPatch, root: Path | None = None, commit: str = "c" * 40
) -> None:
    """The repo seams: prepare (clone + index) and its retriever. No clone, no Ollama.
    Without `root`, the read-only fixture folder (runs that never reach repo_write)."""
    from agentic_qa.automation_repo import PreparedRepo
    from agentic_qa.automation_repo.chunking import analyze
    from agentic_qa.automation_repo.ingest import IngestSummary
    from agentic_qa.automation_repo.inventory import build_profile
    from tests.automation_repo.conftest import DATA
    from tests.automation_repo.test_chunking_and_inventory import FILES
    from tests.knowledge.fakes import FakeRetriever

    root = root or DATA / "with_tests"
    infos = [analyze(p, (root / p).read_bytes()) for p in FILES["with_tests"]]
    prepared = PreparedRepo(
        root=root,
        profile=build_profile(REPO_URL, commit, infos),
        summary=IngestSummary(added=10, updated=0, removed=0, unchanged=0, chunks=14),
    )
    monkeypatch.setenv("APP_AUTOMATION_REPO_URL", REPO_URL)
    monkeypatch.setenv("APP_AUTOMATION_REPO_COMMIT", commit)
    monkeypatch.setattr("agentic_qa.cli.prepare_repo", lambda _s: prepared)
    monkeypatch.setattr("agentic_qa.cli.open_repo_retriever", lambda _s: FakeRetriever())


def test_automation_repo_plans_first_and_the_write_step_gets_the_plan(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sandbox_settings: Settings,
    repo_copy: tuple[Path, str],
) -> None:
    from tests.automation_repo.conftest import git

    root, commit = repo_copy
    _fake_repo(monkeypatch, root, commit)
    model = fake_model(
        draft_call(DRAFT),
        plan_call(PLAN),
        structured_call("ChangePlanDraft", CHANGE_PLAN_ANSWER),
        *_automation_calls(),
        # a local model writes one file per answer (D118): only the content
        structured_call(
            "RepoFileText", {"content": _repo_files_answer(root)["files"][0]["content"]}
        ),
    )
    _use_model(monkeypatch, model)
    args = [a for a in STORY if a != "--no-report"]

    assert main([*args, "--automation-repo", "--approve-policy", "scripts"]) == 0

    out = capsys.readouterr().out
    assert "automation repo: has_tests, 10 files (added=10" in out
    assert "approve_change_plan: approved by policy scripts" in out
    assert (
        "requirement → test_design → repo_analysis → approve_change_plan → automation → "
        "approve_scripts" in out
    )
    write = str(model.calls[-2][1].content)  # the Automation Agent's write prompt
    assert "<change_plan>" in write and "reuse page_object pages/login.page.ts (LoginPage)" in write
    repo_prompt = str(model.calls[-1][1].content)  # repo_write: current file + green tests
    assert "<repo_file>\npath: tests/login.spec.ts\naction: extend" in repo_prompt
    assert "<generated_spec>\nfile: sc-1.spec.ts" in repo_prompt
    trail = "repo_write → approve_repo_changes → apply_repo_changes → check_repo_changes\n"
    assert f"evaluation → {trail}" in out
    assert "automation repo check: not run (run `npm ci` in" in out  # the copy has no Playwright
    branch = git(root, "branch", "--show-current")
    assert branch.startswith("agentic-qa/kan-1-")
    assert f"automation repo: 1 files changed on branch {branch}" in out
    assert git(root, "rev-parse", "HEAD") == commit  # nothing committed
    assert git(root, "status", "--porcelain") == "M tests/login.spec.ts"
    assert "wrong password keeps you on login" in (root / "tests/login.spec.ts").read_text()
    [run] = [p for p in sandbox_settings.sandbox_dir.iterdir() if p.is_dir()]
    assert '"repo_kind": "has_tests"' in (run / "change_plan.json").read_text()
    assert (
        "| 1 | reuse | page_object | `pages/login.page.ts` |"
        in (run / "change_plan.md").read_text()
    )
    assert "## Change plan (automation repo)" in (run / "report.md").read_text()
    assert "## Automation repo changes" in (run / "report.md").read_text()
    assert "+  test('SC-1: wrong password" in (run / "repo_changes.diff").read_text()


def test_a_rejected_change_plan_writes_no_tests(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_repo(monkeypatch)
    model = fake_model(
        draft_call(DRAFT),
        plan_call(PLAN),
        structured_call("ChangePlanDraft", CHANGE_PLAN_ANSWER),
    )  # no automation answers: the Automation Agent must never be called
    _use_model(monkeypatch, model)
    assert main([*STORY, "--automation-repo", "--approve-policy", "reject"]) == 0
    out = capsys.readouterr().out
    assert "approve_change_plan: rejected by policy reject" in out
    [path] = [line for line in out.splitlines() if " → " in line]
    assert path == "requirement → test_design → repo_analysis → approve_change_plan"


def test_no_change_plan_after_the_last_answer_is_its_own_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_repo(monkeypatch)
    bad = {**CHANGE_PLAN_ANSWER, "items": CHANGE_PLAN_ANSWER["items"][:1]}  # no spec item
    model = fake_model(
        draft_call(DRAFT),
        plan_call(PLAN),
        *[structured_call("ChangePlanDraft", bad)] * 3,  # Ollama: three attempts
    )
    _use_model(monkeypatch, model)
    assert main([*STORY, "--automation-repo"]) == EXIT_NO_CHANGE_PLAN
    assert "no change plan: " in capsys.readouterr().err


def test_automation_repo_without_settings_stops_before_any_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _use_model(monkeypatch, fake_model())
    assert main([*STORY, "--automation-repo"]) == EXIT_INTEGRATION
    assert seen == []
    assert "APP_AUTOMATION_REPO_URL" in capsys.readouterr().err


def test_automation_repo_needs_the_real_agents(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--automation-repo"]) == EXIT_INTEGRATION
    assert "need the real agents" in capsys.readouterr().err


def test_policy_scripts_also_accepts_a_change_plan() -> None:
    payload = {"kind": "approve_change_plan", "run_id": "r"}
    assert decide(payload, "qa", "scripts")["approved"] is True
    assert decide(payload, "qa", "reject")["approved"] is False
    repo = {"kind": "approve_repo_changes", "run_id": "r"}  # working tree only, no commit
    assert decide(repo, "qa", "scripts")["approved"] is True
    assert decide(repo, "qa", "reject")["approved"] is False
    assert decide({"kind": "approve_commit"}, "qa", "scripts")["approved"] is False


@pytest.mark.parametrize(
    ("typed", "left", "expected"),
    [
        (["y"], 2, {"approved": True}),
        ([""], 2, {"approved": False}),
        (["no"], 2, {"approved": False}),
        (["x", "Use login.spec.ts"], 1,
         {"approved": False, "change_requested": True, "comment": "Use login.spec.ts"}),
        (["Use login.spec.ts"], 0, {"approved": False}),  # none left: anything but y rejects
    ],
)  # fmt: skip
def test_the_change_plan_can_be_sent_back_in_the_terminal(
    monkeypatch: pytest.MonkeyPatch, typed: list[str], left: int, expected: dict[str, Any]
) -> None:
    answers = iter(typed)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    payload = {"kind": "approve_change_plan", "run_id": "r", "items": [], "changes_left": left}
    assert decide(payload, "qa", "ask") == {**expected, "reviewer": "qa"}


def test_the_repo_changes_gate_prints_the_diff_as_a_diff(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    payload = {
        "kind": "approve_repo_changes",
        "run_id": "r",
        "branch": "agentic-qa/kan-1-0123abcd",
        "files": [],
        "notes": "",
        "diff": "--- a/x.ts\n+++ b/x.ts\n+added line\n",
    }
    assert decide(payload, "qa", "ask") == {"approved": False, "reviewer": "qa"}
    out = capsys.readouterr().out
    assert "--- a/x.ts\n+++ b/x.ts\n+added line\n" in out  # real newlines, not "\n" in JSON
    assert '"diff"' not in out
    assert out.index("+added line") < out.index("Approval needed: write to the automation repo")
    assert "to branch agentic-qa/kan-1-0123abcd" in out


def test_the_repo_write_line_says_what_happened() -> None:
    from agentic_qa.cli import repo_write_line
    from agentic_qa.state import CommitResult, NodeEvent, RepoWriteResult, WorkflowState

    base = WorkflowState(run_id="r", story_id="KAN-1", story="s")
    assert repo_write_line(base) == ""
    written = base.model_copy(
        update={"repo_write": RepoWriteResult(branch="agentic-qa/kan-1-0123abcd", files=("a.ts",))}
    )
    assert repo_write_line(written) == (
        "automation repo: 1 files changed on branch agentic-qa/kan-1-0123abcd (a.ts). "
        "Review with `git -C automation_repo diff`, then commit and push yourself"
    )
    failed = base.model_copy(
        update={"events": [NodeEvent(node="repo_write", detail="error=no acceptable files")]}
    )
    assert repo_write_line(failed) == "automation repo: no changes written (no acceptable files)"
    committed = written.model_copy(
        update={
            "commit": CommitResult(
                target="automation_repo", branch="agentic-qa/kan-1-0123abcd", files=("a.ts",),
                detail="ok",
            )
        }
    )  # fmt: skip
    assert repo_write_line(committed) == (
        "automation repo: 1 files committed on branch agentic-qa/kan-1-0123abcd (a.ts). "
        "Review with `git -C automation_repo show`, then push yourself"
    )


def test_the_commit_line_names_the_repo_it_committed_to() -> None:
    from agentic_qa.cli import commit_line
    from agentic_qa.config import Settings
    from agentic_qa.state import CommitResult, WorkflowState

    settings = Settings()
    base = WorkflowState(run_id="r", story_id="KAN-1", story="s")
    assert commit_line(base, settings) == ""
    repo = CommitResult(
        target="automation_repo", branch="agentic-qa/kan-1-0123abcd", files=("a.ts",), detail=""
    )
    assert commit_line(base.model_copy(update={"commit": repo}), settings) == (
        f"commit: agentic-qa/kan-1-0123abcd in {settings.automation_repo_dir} (1 files, not pushed)"
    )
    sandbox = repo.model_copy(update={"target": "test_repo", "branch": "agentic-qa/" + "0" * 32})
    assert str(settings.test_repo_dir) in commit_line(
        base.model_copy(update={"commit": sandbox}), settings
    )


# ---- --execute <run-id>: start at the execution node with an earlier run's tests ----------

SOURCE_RUN = "e" * 32
EXECUTE = ["--execute", SOURCE_RUN, "--reviewer", "qa", "--no-report"]


def _source_run(settings: Settings) -> Path:
    folder = run_dir(settings, SOURCE_RUN)
    scripts = [
        GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=GOOD_SC1),
        GeneratedScript(path="sc-2.spec.ts", scenario_ids=("SC-2",), code=GOOD_SC2),
    ]
    write_scripts(folder, scripts, PAGES)
    return folder


def test_execute_starts_at_the_approval_before_execution(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sandbox_settings: Settings
) -> None:
    source = _source_run(sandbox_settings)
    before = sorted(p.name for p in source.iterdir())
    monkeypatch.setattr("builtins.input", _answers("y"))
    assert main(["--stub", *EXECUTE]) == 0
    out = capsys.readouterr().out
    assert "execute: 2 tests from run" in out
    assert "approve_scripts → execution → evaluation" in out.splitlines()  # the whole path
    runs = [p for p in sandbox_settings.sandbox_dir.iterdir() if p.name != SOURCE_RUN]
    assert len(runs) == 1  # a NEW run folder; the source run is never touched
    assert sorted(p.name for p in runs[0].glob("*.spec.ts")) == ["sc-1.spec.ts", "sc-2.spec.ts"]
    assert sorted(p.name for p in source.iterdir()) == before


def test_execute_with_real_agents_builds_only_the_models_it_can_reach(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sandbox_settings: Settings,
    _ready_target: respx.Router,
) -> None:
    _source_run(sandbox_settings)
    seen = _use_model(monkeypatch, fake_model())
    monkeypatch.setattr("builtins.input", _answers("y"))
    assert main([*EXECUTE, "--test", "SC-1"]) == 0
    assert sorted(set(seen)) == ["failure_analysis", "self_healing"]
    assert not _ready_target.calls  # no exploration: the runner starts its own ShopFlow
    out = capsys.readouterr().out
    assert "execute: 1 tests from run" in out
    assert "SC-1 passed" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["--stub", "--test", "SC-1", *STORY],  # --test needs --execute
        ["--stub", *EXECUTE, "--story", "x"],  # no story sources with --execute
        [*EXECUTE, "--automation-repo"],
    ],
)
def test_execute_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_execute_unknown_run_or_test_exits_with_no_scripts(
    capsys: pytest.CaptureFixture[str], sandbox_settings: Settings
) -> None:
    assert main(["--stub", *EXECUTE]) == EXIT_NO_SCRIPTS  # no such run folder
    _source_run(sandbox_settings)
    assert main(["--stub", *EXECUTE, "--test", "SC-9"]) == EXIT_NO_SCRIPTS
    assert "no test 'SC-9'" in capsys.readouterr().err


def test_execute_reruns_the_gate_before_anyone_approves(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sandbox_settings: Settings
) -> None:
    _source_run(sandbox_settings)
    _use_model(monkeypatch, fake_model())
    failed = GateResult(ok=False, stage="eslint", errors="no-restricted-syntax")
    monkeypatch.setattr("agentic_qa.cli.run_gate", lambda *_: failed)
    assert main(EXECUTE) == EXIT_NO_SCRIPTS
    assert "no longer passes the gate: eslint" in capsys.readouterr().err


# ---- --repo-tests: the team repo's own tests, from the execution node (D87-D91) -----------

REPO_DATA = Path(__file__).parent / "data" / "repo_runs"
REPO = ["--repo-tests", "--reviewer", "qa", "--no-report"]


def _fake_prepare(calls: list[list[str]]) -> Callable[..., tuple[Any, Path]]:
    """What prepare_repo_suite does, without git or Node: the recorded files as the copy."""
    import json

    from agentic_qa.automation_repo.suite import listed_tests, manifest, repo_run_dir
    from agentic_qa.state import RepoSuite

    def prepare(settings: Settings, run_id: str, patterns: list[str]) -> tuple[Any, Path]:
        calls.append(list(patterns))
        folder = repo_run_dir(settings, run_id)
        shutil.copytree(REPO_DATA / "files", folder)
        listed = listed_tests(json.loads((REPO_DATA / "list.json").read_text()), "chromium")
        suite = RepoSuite(
            repo_url="https://example.test/repo.git",
            repo_commit="a" * 40,
            project="chromium",
            tests=tuple(listed),
            manifest=manifest(folder),
        )
        return suite, folder.parent / "clone"

    return prepare


def _repo_run(folder: Path, settings: Settings, suite: Any) -> RunOutput:
    import json

    text = (REPO_DATA / "passed.json").read_text().replace("<run>", str(folder))
    return RunOutput(exit_code=0, report=json.loads(text), stderr_tail="", duration_ms=10)


def test_repo_tests_start_at_the_approval_and_run_the_repo_copy(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _ready_target: respx.Router,
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr("agentic_qa.cli.prepare_repo_suite", _fake_prepare(calls))
    monkeypatch.setattr("agentic_qa.cli.run_repo_playwright", _repo_run)
    seen = _use_model(monkeypatch, fake_model())
    monkeypatch.setattr("builtins.input", _answers("y"))
    assert main([*REPO, "--test", "@smoke"]) == 0
    assert calls == [["@smoke"]]
    assert sorted(set(seen)) == ["failure_analysis", "self_healing"]
    assert not _ready_target.calls  # the runner starts its own ShopFlow
    out = capsys.readouterr().out
    assert "repo tests: 1 selected at aaaaaaaaaaaa" in out
    assert '"repo_tests": [' in out and "ShopFlow login > logs in" in out  # the approval
    assert "approve_scripts → execution → evaluation" in out.splitlines()
    assert "login-spec-shopflow-login-logs-in-with-valid-credential-9b5d8680 passed" in out


@pytest.mark.parametrize(
    "argv",
    [
        [*REPO, "--execute", "e" * 32],  # two workflows
        [*REPO, "--story", "x"],  # no story sources
        [*REPO, "--automation-repo"],
        [*REPO, "--stub"],  # the repo's real tests only
        ["--test", "@smoke", *STORY],  # --test needs a workflow that runs existing tests
    ],
)
def test_repo_tests_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_repo_tests_preparation_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentic_qa.automation_repo import RepoError
    from agentic_qa.automation_repo.suite import SuiteError

    def not_configured(*_: Any) -> Any:
        raise RepoError("--repo-tests needs APP_AUTOMATION_REPO_URL")

    def no_match(*_: Any) -> Any:
        raise SuiteError("no repo test matches '@nightly'")

    monkeypatch.setattr("agentic_qa.cli.prepare_repo_suite", not_configured)
    assert main(REPO) == EXIT_INTEGRATION
    monkeypatch.setattr("agentic_qa.cli.prepare_repo_suite", no_match)
    assert main([*REPO, "--test", "@nightly"]) == EXIT_NO_SCRIPTS
    err = capsys.readouterr().err
    assert "APP_AUTOMATION_REPO_URL" in err and "no repo test matches '@nightly'" in err


# ---- D94: the app's kind comes from Settings -----------------------------------------------


def test_render_for_takes_the_app_description_from_settings() -> None:
    from agentic_qa.cli import render_for

    shop = render_for("requirement", {}, interactive=False, app_description="a web shop")
    assert "the application under test, a web shop." in " ".join(shop.text.split())
    override = render_for(
        "requirement",
        {"target_app_description": "a CRM"},
        interactive=False,
        app_description="a web shop",
    )
    assert "the application under test, a CRM." in " ".join(
        override.text.split()
    )  # --prompt-var wins
    default = render_for("requirement", {}, interactive=False)
    assert "a web application" in " ".join(default.text.split())
    # a prompt that does not declare it is rendered without it (no "unknown variable")
    render_for("repo_write", {}, interactive=False, app_description="a web shop")


def test_the_app_description_setting_is_one_short_line() -> None:
    from pydantic import ValidationError

    from agentic_qa.config import Settings

    assert Settings().target_app_description == "a web application"
    assert Settings(target_app_description="a web shop").target_app_description == "a web shop"
    for bad in ("", "a\nb", "x" * 41):
        with pytest.raises(ValidationError):
            Settings(target_app_description=bad)
