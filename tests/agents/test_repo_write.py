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
from agentic_qa.automation_repo.apply import sha256
from agentic_qa.automation_repo.chunking import analyze
from agentic_qa.automation_repo.inventory import build_profile
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    ApprovalDecision,
    ChangePlan,
    ChangePlanDraft,
    RepoChangesDraft,
    RepoProfile,
    RepoWriteAction,
    WorkflowState,
)
from tests.automation_repo.conftest import DATA, git
from tests.automation_repo.test_chunking_and_inventory import FILES
from tests.fakes import fake_model, structured_call
from tests.integrations.data import APPROVED, FAILED, GREEN, state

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
        "tests/login-errors.spec.ts: contains the demo password; take credentials from the "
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
