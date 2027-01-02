"""Repo Write Agent: the change plan's files in the repo's style, checked by code, diffed."""

from pathlib import Path
from typing import Any

import pytest

from agentic_qa.agents.repo_write import (
    make_apply_repo_changes_node,
    make_repo_write_node,
    repo_change_problems,
    targets,
)
from agentic_qa.automation.expected_failures import mark
from agentic_qa.automation_repo.apply import sha256
from agentic_qa.automation_repo.chunking import analyze
from agentic_qa.automation_repo.inventory import build_profile
from agentic_qa.integrations.git import repo_commit_draft
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    ApprovalDecision,
    ChangePlan,
    ChangePlanDraft,
    ExecutionResult,
    FiledDefect,
    GeneratedPage,
    PageElement,
    PageModel,
    RepoChangesDraft,
    RepoCheck,
    RepoProfile,
    RepoWriteAction,
    RepoWriteResult,
    TestOutcome,
    WorkflowState,
)
from tests.automation_repo.conftest import DATA, git
from tests.automation_repo.test_chunking_and_inventory import FILES
from tests.fakes import fake_model, structured_call
from tests.integrations.data import APPROVED, BUG, FAILED, GREEN, state

PROMPT = get_prompt("repo_write").render({})
URL = "https://github.com/adarsha89/team-tests.git"
FIXTURE = DATA / "with_tests"
KNOWN = set(FILES["with_tests"])
REJECTED = ApprovalDecision(approved=False, reviewer="qa")


def _item(action: str, kind: str, path: str, symbol: str) -> dict[str, Any]:
    return {"action": action, "kind": kind, "path": path, "symbol": symbol, "reason": "r",
            "scenario_ids": ["SC-1"]}  # fmt: skip


def _plan(commit: str = "c" * 40) -> ChangePlan:
    draft = ChangePlanDraft.model_validate(
        {
            "items": [
                _item("reuse", "fixture", "fixtures/index.ts", "loginPage"),
                _item("extend", "page_object", "pages/login.page.ts", "LoginPage"),
                _item("extend", "spec", "tests/login.spec.ts", "Login"),
                _item("create", "spec", "tests/login-errors.spec.ts", "SC-2: wrong password"),
            ],
            "conventions": "Page objects extend BasePage; tests import test from ../fixtures.",
        }
    )
    return ChangePlan(
        story_id="KAN-7",
        repo_url=URL,
        repo_commit=commit,
        repo_kind="has_tests",
        items=draft.items,
        conventions=draft.conventions,
    )


def _profile(root: Path, commit: str) -> RepoProfile:
    infos = [analyze(p, (root / p).read_bytes()) for p in FILES["with_tests"]]
    return build_profile(URL, commit, infos)


def _current(path: str) -> str:
    return (FIXTURE / path).read_text(encoding="utf-8")


def _spec() -> str:
    head, _, _ = _current("tests/login.spec.ts").rstrip().rpartition("});")
    return (
        head + "\n  test('SC-1: logout returns to login', { tag: '@KAN-7' }, "
        "async ({ page, loginPage }) => {\n"
        "    await loginPage.open();\n    await expect(page).toHaveURL(/login/);\n  });\n});\n"
    )


def _page() -> str:
    old = _current("pages/login.page.ts")
    return old.replace(
        "  private readonly hidden",
        "  readonly errorMessage: Locator = this.page.getByRole('alert');\n"
        "  private readonly hidden",
    )


NEW_SPEC = (
    "import { expect, test } from '../fixtures';\n\n"
    "test('SC-2: wrong password shows an error', { tag: '@KAN-7' }, "
    "async ({ loginPage, demoUser }) => {\n"
    "  await loginPage.login(demoUser, 'wrong');\n"
    "  await expect(loginPage.errorMessage).toBeVisible();\n});\n"
)


def _answer(**replace: str) -> dict[str, Any]:
    files = {
        "pages/login.page.ts": _page(),
        "tests/login.spec.ts": _spec(),
        "tests/login-errors.spec.ts": NEW_SPEC,
        **replace,
    }
    return {"files": [{"path": p, "content": c} for p, c in files.items()], "notes": "n"}


def _problems(answer: dict[str, Any], secrets: tuple[str, ...] = ()) -> list[str]:
    draft = RepoChangesDraft.model_validate(answer)
    return repo_change_problems(draft, targets(_plan()), FIXTURE, KNOWN, secrets)


def _green(plan: ChangePlan, **kw: object) -> WorkflowState:
    return state(execution=GREEN, change_plan=plan, change_plan_approval=APPROVED, **kw)


def _node(root: Path, commit: str, *answers: dict[str, Any]) -> tuple[Any, Any]:
    model = fake_model(*(structured_call("RepoChangesDraft", a) for a in answers))
    node = make_repo_write_node(
        model, PROMPT, root=root, profile=_profile(root, commit), secrets=("s3cret-demo",)
    )
    return node, model


# ---- checks -------------------------------------------------------------------------------


def test_the_planned_files_written_in_the_repos_style_pass() -> None:
    assert targets(_plan()) == {
        "pages/login.page.ts": "extend",
        "tests/login.spec.ts": "extend",
        "tests/login-errors.spec.ts": "create",
    }  # the reuse fixture is never written
    assert _problems(_answer()) == []


def test_only_the_planned_files_and_all_of_them() -> None:
    answer = _answer()
    answer["files"] = [f for f in answer["files"] if f["path"] != "tests/login-errors.spec.ts"]
    answer["files"].append({"path": "fixtures/index.ts", "content": _current("fixtures/index.ts")})
    assert _problems(answer) == [
        "not extend / create items of the change plan, leave them out: fixtures/index.ts",
        "missing files (the complete content of each): tests/login-errors.spec.ts",
    ]


def test_an_extended_file_keeps_every_test_class_and_member() -> None:
    lost_test = "import { expect, test } from '../fixtures';\n\ntest('other', async () => {});\n"
    lost_member = _page().replace("  readonly signIn", "  readonly login_button")
    problems = _problems(
        _answer(**{"tests/login.spec.ts": lost_test, "pages/login.page.ts": lost_member})
    )
    assert problems == [
        "pages/login.page.ts: keep everything the file has, these are gone: LoginPage.signIn",
        "tests/login.spec.ts: keep everything the file has, these are gone: "
        "test 'Login > valid login shows products'",
    ]


def test_create_must_be_new_and_extend_must_exist() -> None:
    swapped: dict[str, RepoWriteAction] = {
        "pages/login.page.ts": "extend",
        "tests/login.spec.ts": "create",
        "tests/login-errors.spec.ts": "extend",
    }
    draft = RepoChangesDraft.model_validate(_answer())
    problems = repo_change_problems(draft, swapped, FIXTURE, KNOWN)
    assert "tests/login.spec.ts: exists in the repo; it was planned as create" in problems
    assert "tests/login-errors.spec.ts: not in the repo; it was planned as extend" in problems


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("'./fixtures'", "./fixtures"),  # tests/fixtures does not exist
        ("'../fixture'", "../fixture"),  # a typo
        ("'../../outside'", "../../outside"),  # leaves the repo
    ],
)
def test_relative_imports_must_resolve_to_a_repo_file(spec: str, expected: str) -> None:
    bad = NEW_SPEC.replace("'../fixtures'", spec)
    [problem] = _problems(_answer(**{"tests/login-errors.spec.ts": bad}))
    assert problem.startswith(
        f"tests/login-errors.spec.ts: imports that resolve to no repo file: {expected}; "
    )


def test_imports_may_use_files_written_in_the_same_answer() -> None:
    uses_new = NEW_SPEC.replace(
        "import { expect, test } from '../fixtures';",
        "import { expect, test } from '../fixtures';\nimport { x } from './login-errors.spec';",
    )
    assert _problems(_answer(**{"tests/login-errors.spec.ts": uses_new})) == []


DIRECT = "import { expect, test } from '@playwright/test';\n\n"
PLAIN = "test('SC-2: x', { tag: '@KAN-7' }, async ({ page }) => {\n  await page.goto('/');\n});\n"


@pytest.mark.parametrize(
    ("head", "refused"),
    [
        (DIRECT, True),
        (
            'import {\n  test as it,\n  expect,\n} from "@playwright/test";\nconst test = it;\n',
            True,
        ),
        ("import * as pw from '@playwright/test';\nconst { test } = pw;\n", True),
        (
            "import { test } from '../fixtures';\nimport { expect } from '@playwright/test';\n",
            False,
        ),
        (
            "import { test } from '../fixtures';\nimport type { Page } from '@playwright/test';\n",
            False,
        ),
        (
            "import { test } from '../fixtures';\n// import { test } from '@playwright/test';\n",
            False,
        ),
    ],
)
def test_a_new_spec_uses_the_repos_own_test(head: str, refused: bool) -> None:
    problems = _problems(_answer(**{"tests/login-errors.spec.ts": head + PLAIN}))
    assert len(problems) == int(refused)
    if refused:
        assert "from the repo's own fixtures ('../fixtures'), not from Playwright" in problems[0]


def test_playwrights_test_is_fine_without_own_fixtures_or_where_it_was(tmp_path: Path) -> None:
    path = "tests/a.spec.ts"
    draft = RepoChangesDraft.model_validate({"files": [{"path": path, "content": DIRECT + PLAIN}]})
    assert repo_change_problems(draft, {path: "create"}, tmp_path, set()) == []
    (tmp_path / "tests").mkdir()
    (tmp_path / path).write_text(DIRECT + PLAIN)
    (tmp_path / "fixtures.ts").write_text(_current("fixtures/index.ts"))
    known = {path, "fixtures.ts"}
    assert repo_change_problems(draft, {path: "extend"}, tmp_path, known) == []
    (tmp_path / path).unlink()  # a new spec in the same repo
    (problem,) = repo_change_problems(draft, {path: "create"}, tmp_path, {"fixtures.ts"})
    assert "('../fixtures')" in problem


def test_no_only_no_new_skip_no_password_and_a_spec_has_tests() -> None:
    only = NEW_SPEC.replace("test('SC-2", "test.only('SC-2")
    skip = NEW_SPEC + "test.skip('later', async () => {});\n"
    secret = NEW_SPEC.replace("'wrong'", "'s3cret-demo'")
    empty = "import { expect, test } from '../fixtures';\n"
    assert _problems(_answer(**{"tests/login-errors.spec.ts": only})) == [
        "tests/login-errors.spec.ts: remove .only"
    ]
    assert _problems(_answer(**{"tests/login-errors.spec.ts": skip})) == [
        "tests/login-errors.spec.ts: no new skipped or fixme tests"
    ]
    assert _problems(_answer(**{"tests/login-errors.spec.ts": secret}), ("s3cret-demo",)) == [
        "tests/login-errors.spec.ts: contains a test user's password; take credentials from the "
        "repo's data / env files instead"
    ]
    assert _problems(_answer(**{"tests/login-errors.spec.ts": empty})) == [
        "tests/login-errors.spec.ts: a spec file needs at least one test(...)"
    ]


# ---- node ---------------------------------------------------------------------------------


def test_good_files_become_hashed_changes_and_a_diff(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    node, model = _node(root, commit, _answer())

    update = node(_green(_plan(commit)))

    changes = update["repo_changes"]
    assert changes.repo_commit == commit
    assert changes.branch == "agentic-qa/kan-7-00000000"
    assert [(f.path, f.action) for f in changes.files] == [
        ("pages/login.page.ts", "extend"),
        ("tests/login-errors.spec.ts", "create"),
        ("tests/login.spec.ts", "extend"),
    ]
    page = changes.files[0]
    assert page.base_sha256 == sha256(_current("pages/login.page.ts"))
    assert (page.added, page.removed) == (1, 0)
    assert changes.files[1].base_sha256 is None
    assert "+  readonly errorMessage: Locator = this.page.getByRole('alert');" in changes.diff
    assert "--- /dev/null\n+++ b/tests/login-errors.spec.ts" in changes.diff
    assert update["events"][0].detail == (
        f"attempt=1 files=3 +{sum(f.added for f in changes.files)} "
        f"-0 branch=agentic-qa/kan-7-00000000"
    )
    message = str(model.calls[0][1].content)
    assert "<change_plan>" in message
    assert "<repo_file>\npath: fixtures/index.ts\naction: reuse" in message
    assert "<repo_file>\npath: tests/login.spec.ts\naction: extend" in message
    assert "<generated_spec>\nfile: sc-1.spec.ts" in message
    assert git(root, "status", "--porcelain") == ""  # drafting writes nothing


def test_problems_go_back_once_then_pass(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    only = NEW_SPEC.replace("test('SC-2", "test.only('SC-2")
    node, model = _node(root, commit, _answer(**{"tests/login-errors.spec.ts": only}), _answer())

    update = node(_green(_plan(commit)))

    assert "tests/login-errors.spec.ts: remove .only" in str(model.calls[-1][-1].content)
    detail = update["events"][0].detail
    assert detail.startswith("attempt=2 ")
    assert "first_try='tests/login-errors.spec.ts: remove .only'" in detail


def test_two_bad_answers_write_nothing_and_do_not_stop_the_run(
    repo_copy: tuple[Path, str],
) -> None:
    root, commit = repo_copy
    bad = _answer(**{"tests/login-errors.spec.ts": NEW_SPEC.replace("test(", "test.only(")})
    node, _ = _node(root, commit, bad, bad)

    update = node(_green(_plan(commit)))

    assert "repo_changes" not in update
    assert update["events"][0].detail.startswith(
        "error=no acceptable files after 2 attempts: tests/login-errors.spec.ts: remove .only"
    )
    assert len(update["usage"]) == 2


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"change_plan_approval": REJECTED}, "no approved change plan"),
        ({"execution": FAILED}, "scripts not approved or not green"),
        ({"script_approval": REJECTED}, "scripts not approved or not green"),
    ],
)
def test_skipped_without_an_approved_plan_or_a_green_run(
    repo_copy: tuple[Path, str], kw: dict[str, object], why: str
) -> None:
    root, commit = repo_copy
    node, model = _node(root, commit)  # no answers: the model must not be called
    s = _green(_plan(commit)).model_copy(update=kw)
    assert node(s)["events"][0].detail == f"skipped ({why})"


def test_a_plan_that_only_reuses_writes_nothing(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    plan = _plan(commit)
    reuse_only = plan.model_copy(update={"items": plan.items[:1]})
    node, _ = _node(root, commit)
    assert node(_green(reuse_only))["events"][0].detail == (
        "skipped (the change plan only reuses files)"
    )


def test_apply_writes_the_approved_files_on_a_branch_without_a_commit(
    repo_copy: tuple[Path, str],
) -> None:
    root, commit = repo_copy
    node, _ = _node(root, commit, _answer())
    drafted = _green(_plan(commit), **node(_green(_plan(commit))))
    apply = make_apply_repo_changes_node(root)

    update = apply(drafted.model_copy(update={"repo_changes_approval": APPROVED}))

    assert update["events"][0].detail == (
        "branch=agentic-qa/kan-7-00000000 files=3 (not committed)"
    )
    assert git(root, "branch", "--show-current") == "agentic-qa/kan-7-00000000"
    assert git(root, "rev-parse", "HEAD") == commit
    assert (root / "tests/login-errors.spec.ts").read_text() == NEW_SPEC
    assert [line.strip() for line in git(root, "status", "--porcelain").splitlines()] == [
        "M pages/login.page.ts",
        "M tests/login.spec.ts",
        "?? tests/login-errors.spec.ts",
    ]


def test_apply_reports_a_changed_clone_instead_of_writing(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    node, _ = _node(root, commit, _answer())
    drafted = _green(_plan(commit), **node(_green(_plan(commit))))
    (root / "pages/login.page.ts").write_text("// edited by hand\n", encoding="utf-8")

    update = make_apply_repo_changes_node(root)(
        drafted.model_copy(update={"repo_changes_approval": APPROVED})
    )

    assert update["events"][0].detail.startswith("error=the clone has uncommitted changes: ")
    assert "repo_write" not in update
    assert not (root / "tests/login-errors.spec.ts").exists()


def test_a_ported_spec_without_the_story_tag_goes_back() -> None:
    from agentic_qa.agents.repo_write import repo_change_problems
    from agentic_qa.state import RepoChangesDraft

    untagged = NEW_SPEC.replace("{ tag: '@KAN-7' }, ", "")
    draft = RepoChangesDraft.model_validate(_answer(**{"tests/login-errors.spec.ts": untagged}))
    problems = repo_change_problems(draft, targets(_plan()), FIXTURE, KNOWN, (), "@KAN-7")
    assert problems == [
        "tests/login-errors.spec.ts: tag every test you add with the story, next to the repo's "
        "own tags: test('SC-1: …', { tag: '@KAN-7' }, async ({ page }) => { … })"
    ]
    tagged = RepoChangesDraft.model_validate(_answer())
    assert repo_change_problems(tagged, targets(_plan()), FIXTURE, KNOWN, (), "@KAN-7") == []


def test_a_known_failure_must_carry_its_mark_in_the_repo_file(repo_copy: tuple[Path, str]) -> None:
    """D116: the tests are approved although they fail; the repo's copy says so, or goes back."""
    root, commit = repo_copy
    failed = tuple(
        TestOutcome(test_id=i, status="failed", duration_ms=1, error="x") for i in ("SC-1", "SC-2")
    )
    known = _green(_plan(commit)).model_copy(
        update={
            "execution": ExecutionResult(outcomes=failed, exit_code=1),
            "diagnoses": tuple(BUG.model_copy(update={"test_id": i}) for i in ("SC-1", "SC-2")),
            "filed_defects": (
                FiledDefect(
                    fingerprint="aqa-0000abcd",
                    key="KAN-50",
                    created=True,
                    test_ids=("SC-1", "SC-2"),
                ),
            ),
        }
    )
    bugs = {"SC-1": "KAN-50", "SC-2": "KAN-50"}
    right = _answer(
        **{
            "tests/login.spec.ts": mark(_spec(), bugs),
            "tests/login-errors.spec.ts": mark(NEW_SPEC, bugs),
        }
    )
    node, model = _node(root, commit, _answer(), right)
    out = node(known)
    assert "test.fail(true, 'Known bug KAN-50 (SC-1)" in out["repo_changes"].diff
    asked = str(model.calls[0][-1].content)
    assert "ran against the app" in asked and "test.fail(true, 'Known bug KAN-50" in asked
    assert "attempt=2" in out["events"][0].detail
    assert "missing as the first line" in out["events"][0].detail


def test_tests_approved_while_failing_are_ported_as_they_are(repo_copy: tuple[Path, str]) -> None:
    """D117: "Review the failed run" approved: the failures don't keep the tests out."""
    root, commit = repo_copy
    red = _green(_plan(commit)).model_copy(update={"execution": FAILED})
    accepted = red.model_copy(update={"failure_review": APPROVED})
    node, model = _node(root, commit, _answer())
    out = node(accepted)
    assert out["repo_changes"].files and "test.fail" not in out["repo_changes"].diff
    asked = str(model.calls[0][-1].content)
    assert "ran against the app" in asked and "do not fix, weaken or skip them" in asked

    written = RepoWriteResult(
        branch=out["repo_changes"].branch, files=tuple(f.path for f in out["repo_changes"].files)
    )
    check = RepoCheck(ran=True, outcomes=FAILED.outcomes)
    done = {**out, "repo_changes_approval": APPROVED, "repo_write": written, "repo_check": check}
    done = {k: v for k, v in done.items() if k in WorkflowState.model_fields and k != "events"}
    draft = repo_commit_draft(accepted.model_copy(update=done))  # they fail in the repo too
    assert draft is not None and "Failing tests: " in draft.message
    assert repo_commit_draft(red.model_copy(update=done)) is None  # nobody approved them


def test_an_answer_ollama_stopped_does_not_stop_the_run(
    repo_copy: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ollama import ResponseError

    class Stopped:
        def invoke(self, _: Any) -> Any:
            raise ResponseError("prediction aborted, token repeat limit reached")

    root, commit = repo_copy
    model = fake_model(structured_call("RepoChangesDraft", _answer()))
    monkeypatch.setattr(type(model), "with_structured_output", lambda *_a, **_k: Stopped())
    node = make_repo_write_node(model, PROMPT, root=root, profile=_profile(root, commit))
    out = node(_green(_plan(commit)))
    assert "repo_changes" not in out and "token repeat limit" in out["events"][0].detail


# ---- one file per answer (D118) ------------------------------------------------------------

FILE_PROMPT = get_prompt("repo_write_file").render({})
ORDER = ["pages/login.page.ts", "tests/login-errors.spec.ts", "tests/login.spec.ts"]


def _file_node(root: Path, commit: str, *contents: str) -> tuple[Any, Any]:
    model = fake_model(*(structured_call("RepoFileText", {"content": c}) for c in contents))
    node = make_repo_write_node(
        model,
        PROMPT,
        root=root,
        profile=_profile(root, commit),
        secrets=("s3cret-demo",),
        file_prompt=FILE_PROMPT,
    )
    return node, model


def _ran(plan: ChangePlan) -> WorkflowState:
    """A green run whose page used the one locator _page() adds."""
    alert = PageElement.model_validate({"name": "alert", "locator": {"target": {"role": "alert"}}})
    page = GeneratedPage(
        path="pages/login.page.ts",
        model=PageModel(
            name="LoginPage",
            url_path="/login",
            elements=(alert,),
        ),
        code="readonly alert = this.page.getByRole('alert');",
    )
    return _green(plan).model_copy(update={"pages": (page,)})


def test_files_are_asked_for_one_at_a_time(repo_copy: tuple[Path, str]) -> None:
    """SHOP-15, 2026-12-26: gpt-oss:20b answered the first of four files and stopped, twice."""
    root, commit = repo_copy
    node, model = _file_node(root, commit, _page(), NEW_SPEC, _spec())
    out = node(_ran(_plan(commit)))
    assert sorted(f.path for f in out["repo_changes"].files) == sorted(ORDER)
    assert out["events"][0].detail.endswith(
        "attempts=login.page.ts:1,login-errors.spec.ts:1,login.spec.ts:1"
    )
    asked = [str(m[-1].content) for m in model.calls]
    for text, path in zip(asked, ORDER, strict=True):
        assert text.rsplit("Write this file now: ", 1)[1].startswith(path)
    assert "<written_file>" not in asked[0]
    assert "<written_file>\npath: pages/login.page.ts" in asked[1]  # the spec sees the page
    same = asked[0].split("Write this file now")[0]
    assert all(text.startswith(same) for text in asked)  # Ollama reads the shared part once


def test_a_bad_file_is_asked_again_alone(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    bad = NEW_SPEC.replace("test(", "test.only(")
    node, model = _file_node(root, commit, _page(), bad, NEW_SPEC, _spec())
    out = node(_ran(_plan(commit)))
    assert "login-errors.spec.ts:2" in out["events"][0].detail and len(out["usage"]) == 4
    again = str(model.calls[2][-1].content)
    assert "remove .only" in again and "<your_last_answer>" in again and "test.only(" in again


def test_a_file_that_never_passes_ends_the_step_not_the_run(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    guessed = _page().replace("getByRole('alert')", "locator('.error')")
    node, _ = _file_node(root, commit, guessed, guessed, guessed)
    out = node(_ran(_plan(commit)))
    assert "repo_changes" not in out and len(out["usage"]) == 3
    detail = out["events"][0].detail
    assert detail.startswith("error=pages/login.page.ts not written after 3 attempts (0 of 3")
    assert "never used against the app: '.error'" in detail


def test_the_plans_code_sketches_are_not_shown(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    plan = _plan(commit)
    items = tuple(i.model_copy(update={"details": "input[name=guess]"}) for i in plan.items)
    node, model = _file_node(root, commit, _page(), NEW_SPEC, _spec())
    node(_ran(plan.model_copy(update={"items": items})))
    assert "input[name=guess]" not in str(model.calls[0][-1].content)


def test_each_known_bugs_mark_goes_into_its_own_spec(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    plan = _plan(commit)
    items = tuple(
        i.model_copy(update={"scenario_ids": ("SC-2",)}) if "errors" in i.path else i
        for i in plan.items
    )
    failed = tuple(
        TestOutcome(test_id=i, status="failed", duration_ms=1, error="x") for i in ("SC-1", "SC-2")
    )
    filed = FiledDefect(
        fingerprint="aqa-0000abcd", key="KAN-50", created=True, test_ids=("SC-1", "SC-2")
    )
    known = _ran(plan.model_copy(update={"items": items})).model_copy(
        update={
            "execution": ExecutionResult(outcomes=failed, exit_code=1),
            "diagnoses": tuple(BUG.model_copy(update={"test_id": i}) for i in ("SC-1", "SC-2")),
            "filed_defects": (filed,),
        }
    )
    errors, login = mark(NEW_SPEC, {"SC-2": "KAN-50"}), mark(_spec(), {"SC-1": "KAN-50"})
    node, model = _file_node(root, commit, _page(), NEW_SPEC, errors, login)
    out = node(known)
    assert out["repo_changes"].diff.count("test.fail(true, 'Known bug KAN-50") == 2
    again = str(model.calls[2][-1].content).rsplit("did not pass the checks", 1)[1]
    assert "(SC-2)" in again and "(SC-1)" not in again


def test_repo_profile_and_valid_relative_imports_are_shown(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    node, model = _file_node(root, commit, _page(), NEW_SPEC, _spec())
    node(_ran(_plan(commit)))
    first_prompt = str(model.calls[0][-1].content)
    assert "<repo_profile>" in first_prompt
    spec_prompt = str(model.calls[1][-1].content)
    assert "Valid relative imports from tests/login-errors.spec.ts:" in spec_prompt
    assert "../fixtures" in spec_prompt
    assert "../pages/login.page" in spec_prompt


def test_reconcile_plan_adds_missing_generated_page_object(repo_copy: tuple[Path, str]) -> None:
    """f3280777: repo_analysis ran before exploration and missed CartPage; repo_write adds it
    so the spec can import CartPage instead of failing on an unresolvable import."""
    from agentic_qa.state import GeneratedScript

    root, commit = repo_copy
    elem = PageElement.model_validate({"name": "alert", "locator": {"target": {"role": "alert"}}})
    cart = GeneratedPage(
        path="pages/cart.page.ts",
        model=PageModel(name="CartPage", url_path="/cart", elements=(elem,)),
        code="export class CartPage {}",
    )
    login = GeneratedPage(
        path="pages/login.page.ts",
        model=PageModel(name="LoginPage", url_path="/login", elements=(elem,)),
        code="readonly alert = this.page.getByRole('alert');",
    )
    script = GeneratedScript(
        path="sc-2.spec.ts",
        scenario_ids=("SC-2",),
        code=(
            "import { test } from './fixtures';\n"
            "test('SC-2', async ({ loginPage, cartPage }) => {\n"
            "  await loginPage.open();\n  await cartPage.goto();\n});\n"
        ),
    )
    plan = _plan(commit)
    state_with_cart = _ran(plan).model_copy(update={"pages": (login, cart), "scripts": (script,)})
    cart_ts = (
        "import { BasePage } from '../pages/base.page';\n\n"
        "export class CartPage extends BasePage {}\n"
    )
    # spec imports ../../cart.page -> repair_relative_imports fixes it to ../pages/cart.page
    spec_with_short_import = NEW_SPEC.replace(
        "import { expect, test } from '../fixtures';",
        "import { expect, test } from './fixtures';\nimport { CartPage } from '../../cart.page';",
    )
    node, _ = _file_node(root, commit, cart_ts, _page(), spec_with_short_import, _spec())
    out = node(state_with_cart)
    assert "repo_changes" in out, out["events"]
    written = {f.path: f.content for f in out["repo_changes"].files}
    assert "pages/cart.page.ts" in written
    assert "from '../fixtures'" in written["tests/login-errors.spec.ts"]
    assert "from '../pages/cart.page'" in written["tests/login-errors.spec.ts"]


def test_fenced_ts_fallback_recovers_when_json_parsing_fails(repo_copy: tuple[Path, str]) -> None:
    from langchain_core.messages import AIMessage

    root, commit = repo_copy
    fenced_page = AIMessage(f"Here is the file:\n```ts\n{_page()}\n```")
    model = fake_model(
        fenced_page,
        structured_call("RepoFileText", {"content": NEW_SPEC}),
        structured_call("RepoFileText", {"content": _spec()}),
    )
    node = make_repo_write_node(
        model, PROMPT, root=root, profile=_profile(root, commit), file_prompt=FILE_PROMPT
    )
    out = node(_ran(_plan(commit)))
    assert sorted(f.path for f in out["repo_changes"].files) == sorted(ORDER)
