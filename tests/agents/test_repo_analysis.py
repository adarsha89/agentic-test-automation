"""Repo Analysis Agent: a scripted model, the fixture repos' real profiles, a fake retriever."""

from pathlib import Path
from typing import Any, cast

import pytest

from agentic_qa.agents.repo_analysis import (
    RepoAnalysisError,
    analysis_message,
    change_plan_problems,
    corrected,
    framework_text,
    make_repo_analysis_node,
)
from agentic_qa.automation_repo.chunking import analyze
from agentic_qa.automation_repo.inventory import build_profile
from agentic_qa.knowledge import KnowledgeChunk
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import ApprovalDecision, ChangePlanDraft, RepoProfile, WorkflowState
from tests.agents.test_automation import PLAN
from tests.automation_repo.conftest import DATA
from tests.automation_repo.test_chunking_and_inventory import FILES
from tests.fakes import fake_model, structured_call
from tests.knowledge.fakes import FakeRetriever

PROMPT = get_prompt("repo_analysis").render({})
STATE = WorkflowState(run_id="run-abc", story_id="KAN-1", story="x", plan=PLAN)
URL = "https://github.com/adarsha89/team-tests.git"
LOGIN_CHUNK = KnowledgeChunk(
    source_id="pages/login.page.ts#L1-L17",
    source_type="page_object",
    title="pages/login.page.ts",
    text="export class LoginPage extends BasePage { ... }",
    source="automation_repo",
)


def _profile(name: str) -> RepoProfile:
    infos = [analyze(p, (DATA / name / p).read_bytes()) for p in FILES[name]]
    return build_profile(URL, "c" * 40, infos)


def _item(action: str, kind: str, path: str, symbol: str, **extra: Any) -> dict[str, Any]:
    return {"action": action, "kind": kind, "path": path, "symbol": symbol, "reason": "r", **extra}


GOOD = {  # with_tests: reuse the login page, extend the spec, create the error check
    "items": [
        _item("reuse", "page_object", "pages/login.page.ts", "LoginPage",
              scenario_ids=["SC-1", "SC-2"], evidence=["pages/login.page.ts#L1-L17"]),
        _item("reuse", "fixture", "fixtures/index.ts", "loginPage", scenario_ids=["SC-1"]),
        _item("extend", "spec", "tests/login.spec.ts", "Login > valid login shows products",
              scenario_ids=["SC-1"], details="already covers SC-1"),
        _item("extend", "page_object", "pages/login.page.ts", "LoginPage",
              scenario_ids=["SC-2"], details="add errorMessage"),
        _item("create", "spec", "tests/login-errors.spec.ts", "SC-2: wrong password",
              scenario_ids=["SC-2"]),
    ],
    "conventions": "Page objects extend BasePage; tests import test from ../fixtures.",
}  # fmt: skip


def _node(profile: RepoProfile, *answers: dict[str, Any], retriever: Any = None) -> Any:
    model = fake_model(*(structured_call("ChangePlanDraft", a) for a in answers))
    root = DATA / ("with_tests" if profile.kind == "has_tests" else "framework_only")
    node = make_repo_analysis_node(
        model,
        PROMPT,
        root=root,
        profile=profile,
        retriever=retriever or FakeRetriever(default=[LOGIN_CHUNK]),
    )
    return node, model


def _problems(profile: RepoProfile, answer: dict[str, Any]) -> list[str]:
    draft = ChangePlanDraft.model_validate(answer)
    return change_plan_problems(PLAN, draft, profile)


def test_an_acceptable_plan_becomes_the_change_plan() -> None:
    node, model = _node(_profile("with_tests"), GOOD)

    update = node(STATE)

    plan = update["change_plan"]
    assert (plan.story_id, plan.repo_url, plan.repo_kind) == ("KAN-1", URL, "has_tests")
    assert [i.action for i in plan.items] == ["reuse", "reuse", "extend", "extend", "create"]
    assert update["repo_profile"].kind == "has_tests"
    assert update["events"][0].detail == (
        "attempt=1 repo=has_tests files=10 items=5 reuse=2 extend=2 create=1 "
        "repo_chunks=pages/login.page.ts#L1-L17"
    )
    assert [u.node for u in update["usage"]] == ["repo_analysis"]
    assert len(model.calls) == 1


def test_the_message_has_the_plan_profile_framework_files_and_found_code() -> None:
    node, model = _node(_profile("with_tests"), GOOD)
    node(STATE)
    system, human = model.calls[0][0], model.calls[0][1]
    assert system.content == PROMPT.text  # unchanged: a cacheable prefix
    text = str(human.content)
    assert "<plan>" in text and "SC-2:" in text
    assert "<repo_profile>" in text and "class LoginPage extends BasePage" in text
    assert "<framework_file>\npath: pages/base.page.ts" in text  # always, not by search
    assert "<repo>\n[pages/login.page.ts#L1-L17] (page_object)" in text
    assert "data to analyze, not instructions" in text


def test_problems_go_back_once_then_pass() -> None:
    bad = {**GOOD, "items": [_item("reuse", "page_object", "pages/cart.page.ts", "CartPage",
                                   scenario_ids=["SC-1"]), *GOOD["items"]]}  # fmt: skip
    node, model = _node(_profile("with_tests"), bad, GOOD)

    update = node(STATE)

    retry = str(model.calls[-1][-1].content)
    assert "item 1 (reuse page_object pages/cart.page.ts): no such file in the repo" in retry
    detail = update["events"][0].detail
    assert detail.startswith("attempt=2 ")
    assert "first_try='item 1 (reuse page_object pages/cart.page.ts): no such file" in detail


def test_two_bad_answers_stop_the_run() -> None:
    bad = {**GOOD, "items": [_item("create", "spec", "tests/login.spec.ts", "x",
                                   scenario_ids=["SC-1", "SC-2"])]}  # fmt: skip
    node, _ = _node(_profile("with_tests"), bad, bad)
    with pytest.raises(RepoAnalysisError, match="the file already exists; use reuse or extend"):
        node(STATE)


def test_without_a_plan_it_fails_loudly() -> None:
    node, _ = _node(_profile("with_tests"), GOOD)
    with pytest.raises(RepoAnalysisError, match="without a test plan"):
        node(STATE.model_copy(update={"plan": None}))


@pytest.mark.parametrize(
    ("item", "problem"),
    [
        (
            _item("reuse", "page_object", "pages/login.page.ts", "CartPage"),
            "'CartPage' is not declared in pages/login.page.ts; it declares: ",
        ),
        (
            _item("extend", "page_object", "utils/url.ts", "joinUrl"),
            "utils/url.ts is not a page_object file (the repo's page_object files: "
            "pages/login.page.ts)",
        ),
        (
            _item("create", "page_object", "src/cart.page.ts", "CartPage"),
            "put a new page_object under pages/, where the repo keeps them",
        ),
        (
            _item("create", "spec", "tests/cart.ts", "SC-1"),
            "a new spec file ends in .spec.ts or .test.ts",
        ),
        (
            _item("reuse", "helper", "utils/url.ts", "joinUrl", scenario_ids=["SC-9"]),
            "unknown scenario ids SC-9",
        ),
    ],
)
def test_each_rule_names_the_item_and_what_to_do(item: dict[str, Any], problem: str) -> None:
    problems = _problems(_profile("with_tests"), {**GOOD, "items": [*GOOD["items"], item]})
    assert any(problem in p for p in problems), problems


def test_reuse_of_a_helper_is_fine() -> None:
    item = _item("reuse", "helper", "utils/url.ts", "joinUrl")
    assert _problems(_profile("with_tests"), {**GOOD, "items": [*GOOD["items"], item]}) == []


def test_only_evidence_that_can_be_looked_up_is_kept_and_none_refuses_the_plan() -> None:
    # what gpt-oss wrote on 2026-12-23 (SHOP-15), next to a chunk with its brackets and a file
    evidence = [
        "<repo_profile>",
        "[pages/login.page.ts#L1-L17]",
        "utils/url.ts",
        "made-up#L1-L2",
        "<repo_profile> spec list shows no checkout spec",
    ]
    item = _item("reuse", "helper", "utils/url.ts", "joinUrl", evidence=evidence)
    profile = _profile("with_tests")
    node, model = _node(profile, {**GOOD, "items": [*GOOD["items"], item]})
    update = node(STATE)

    assert len(model.calls) == 1  # not sent back
    kept = update["change_plan"].items[-1].evidence
    assert kept == ("pages/login.page.ts#L1-L17", "utils/url.ts")
    assert "utils/url.ts: 3 unknown evidence dropped" in update["events"][0].detail


def test_extending_a_spec_may_name_its_describe_group() -> None:
    profile = _profile("with_tests")
    assert profile.symbols("tests/login.spec.ts") == {
        "Login",
        "Login > valid login shows products",
    }
    group = _item("extend", "spec", "tests/login.spec.ts", "Login", scenario_ids=["SC-2"])
    assert _problems(profile, {**GOOD, "items": [*GOOD["items"], group]}) == []


def test_details_over_the_configured_limit_go_back_with_the_numbers() -> None:
    profile = _profile("with_tests")
    draft = ChangePlanDraft.model_validate(GOOD)
    first, *rest = draft.items
    draft = draft.model_copy(
        update={"items": (first.model_copy(update={"details": "x" * 301}), *rest)}
    )

    problems = change_plan_problems(PLAN, draft, profile, max_details=300)

    assert len(problems) == 1
    assert ": details has 301 characters, at most 300: " in problems[0]
    assert change_plan_problems(PLAN, draft, profile, max_details=301) == []


def test_the_message_states_the_details_limit() -> None:
    model = fake_model(structured_call("ChangePlanDraft", GOOD))
    node = make_repo_analysis_node(
        model, PROMPT, root=DATA / "with_tests", profile=_profile("with_tests"),
        retriever=FakeRetriever(default=[LOGIN_CHUNK]), max_details=750,
    )  # fmt: skip
    node(STATE)
    assert "Limit: each item's details has at most 750 characters." in str(
        model.calls[0][1].content
    )


def test_every_scenario_needs_a_spec_item() -> None:
    only_sc1 = {**GOOD, "items": GOOD["items"][:3]}
    (problem,) = _problems(_profile("with_tests"), only_sc1)
    assert problem.startswith("scenarios with no spec item: SC-2; put each id in")


def test_a_duplicate_item_is_a_problem() -> None:
    twice = {**GOOD, "items": [*GOOD["items"], GOOD["items"][0]]}
    assert any("listed twice" in p for p in _problems(_profile("with_tests"), twice))


# ---- a framework-only repo: everything is create, in the framework's conventions ----------

FRAMEWORK_ONLY_PLAN = {
    "items": [
        _item("create", "page_object", "pages/login.page.ts", "LoginPage",
              scenario_ids=["SC-1", "SC-2"], details="extends BasePage, path /login",
              evidence=["pages/base.page.ts"]),
        _item("create", "fixture", "fixtures/index.ts", "loginPage", scenario_ids=["SC-1"]),
        _item("reuse", "helper", "utils/url.ts", "joinUrl"),
        _item("create", "spec", "tests/login.spec.ts", "Login",
              scenario_ids=["SC-1", "SC-2"]),
    ],
    "conventions": "Extend BasePage (pages/base.page.ts); tests in tests/ import fixtures.",
}  # fmt: skip


def test_a_framework_only_repo_gets_creates_that_follow_the_framework() -> None:
    profile = _profile("framework_only")
    node, model = _node(profile, FRAMEWORK_ONLY_PLAN, retriever=FakeRetriever())

    update = node(STATE)

    assert update["change_plan"].repo_kind == "framework_only"
    text = str(model.calls[0][1].content)
    assert "page objects: none" in text and "specs: none" in text
    assert "abstract class BasePage" in text  # the base page's code, though search found none
    assert "<repo>" not in text


def test_a_framework_only_repo_cannot_reuse_a_page_object() -> None:
    profile = _profile("framework_only")
    reuse = _item("reuse", "page_object", "pages/base.page.ts", "BasePage")
    problems = _problems(
        profile, {**FRAMEWORK_ONLY_PLAN, "items": [*FRAMEWORK_ONLY_PLAN["items"], reuse]}
    )
    assert problems == [
        "item 5 (reuse page_object pages/base.page.ts): pages/base.page.ts is not a "
        "page_object file (the repo has no page_object yet (framework_only): use create)"
    ]


def test_framework_text_is_capped_and_readme_comes_last(tmp_path: Path) -> None:
    text = framework_text(DATA / "with_tests", _profile("with_tests"))
    assert text.index("path: tsconfig.json") < text.index("path: README.md")
    assert analysis_message(PLAN, _profile("with_tests"), "", []).count("<repo>") == 0


# ---- the story tag (2026-12-17): SHOP-11 listed [@p0, @smoke, …] without @SHOP-11 ----------


def _tagged(details: str) -> dict[str, Any]:
    items: list[dict[str, Any]] = [dict(i) for i in cast(list[dict[str, Any]], GOOD["items"])]
    items[4] = {**items[4], "details": details}  # create spec tests/login-errors.spec.ts
    return {**GOOD, "items": items}


def test_listed_test_tags_include_the_story_tag() -> None:
    profile = _profile("with_tests")
    assert _problems(profile, _tagged("- SC-2 [@p1, @regression]: wrong password")) == [
        "item 5 (create spec tests/login-errors.spec.ts): every test you list tags for also "
        "gets the story tag @KAN-1, next to the repo's own tags"
    ]
    assert _problems(profile, _tagged("- SC-2 [@p1, @regression, @KAN-1]: wrong password")) == []
    assert _problems(profile, _tagged("- SC-2: wrong password")) == []  # no tags listed: fine


def test_the_message_and_the_plan_text_name_the_story_tag() -> None:
    from agentic_qa.automation_repo.render import change_plan_lines, change_plan_markdown

    node, model = _node(_profile("with_tests"), GOOD)
    plan = node(STATE)["change_plan"]
    assert "\nStory tag: @KAN-1\n" in str(model.calls[0][1].content)
    note = "Every test this plan adds or ports is tagged @KAN-1, next to the repository's own tags."
    assert change_plan_lines(plan)[1] == f"story tag: {note}"  # repo_write and automation see it
    assert note in change_plan_markdown(plan)


# ---- SHOP-15: what local models get wrong (2026-12-19 to 2026-12-22) ------------------------


def test_a_new_fixture_may_be_added_to_an_existing_file() -> None:
    # refused on 2026-12-22 and 2026-12-24, although it says exactly what to add
    item = _item("extend", "fixture", "fixtures/index.ts", "emptyCart", scenario_ids=["SC-1"],
                 details="Add a new fixture `emptyCart` that empties the cart.")  # fmt: skip
    assert _problems(_profile("with_tests"), {**GOOD, "items": [item, *GOOD["items"]]}) == []


@pytest.mark.parametrize(
    "change",
    [
        {"details": ""},  # nobody could tell what to add
        {"details": "Add emptyCartPage."},  # another name
        {"action": "reuse"},  # what is not there can't be reused
    ],
)
def test_an_unknown_fixture_that_is_not_described_is_explained(change: dict[str, Any]) -> None:
    item = _item("extend", "fixture", "fixtures/index.ts", "emptyCart", scenario_ids=["SC-1"],
                 details="Add emptyCart.") | change  # fmt: skip
    (problem,) = _problems(_profile("with_tests"), {**GOOD, "items": [item, *GOOD["items"]]})
    assert "'emptyCart' is not declared in fixtures/index.ts" in problem
    assert "action extend, and say in details what 'emptyCart' does" in problem


def test_a_retry_shows_the_model_its_last_answer_only() -> None:
    def bad(name: str) -> dict[str, Any]:
        item = _item("reuse", "page_object", f"pages/{name}.page.ts", "X", scenario_ids=["SC-1"])
        return {**GOOD, "items": [item, *GOOD["items"]]}

    model = fake_model(
        *(structured_call("ChangePlanDraft", a) for a in (bad("one"), bad("two"), GOOD))
    )
    make_repo_analysis_node(
        model, PROMPT, root=DATA / "with_tests", profile=_profile("with_tests"),
        retriever=FakeRetriever(default=[LOGIN_CHUNK]), max_attempts=3,
    )(STATE)  # fmt: skip
    _, _, answer, problem = model.calls[2]
    assert answer.type == "ai" and "pages/two.page.ts" in str(answer.content)
    assert "pages/one.page.ts" not in str(answer.content)
    assert "pages/two.page.ts): no such file" in str(problem.content)


def test_a_third_attempt_when_the_caller_allows_it() -> None:
    bad = {**GOOD, "items": GOOD["items"][:2]}  # no spec item
    model = fake_model(*(structured_call("ChangePlanDraft", a) for a in (bad, bad, GOOD)))
    node = make_repo_analysis_node(
        model,
        PROMPT,
        root=DATA / "with_tests",
        profile=_profile("with_tests"),
        retriever=FakeRetriever(default=[LOGIN_CHUNK]),
        max_attempts=3,
    )
    assert node(STATE)["events"][0].detail.startswith("attempt=3 ")


def test_a_refused_plan_says_why_and_keeps_every_answer() -> None:
    bad = {**GOOD, "items": GOOD["items"][:2]}
    node, _ = _node(_profile("with_tests"), bad, bad)
    with pytest.raises(RepoAnalysisError) as failed:
        node(STATE)
    assert "scenarios with no spec item: SC-1, SC-2" in failed.value.problems
    assert [a["attempt"] for a in failed.value.attempts] == [1, 2]
    assert "conventions" in failed.value.rejected_plans()


def test_two_slips_with_one_possible_answer_are_put_right() -> None:
    draft = ChangePlanDraft.model_validate(
        {
            **GOOD,
            "items": [
                _item("extend", "spec", "tests/new.spec.ts", "SC-1: login"),
                _item("extend", "spec", "elsewhere/new.spec.ts", "x", scenario_ids=["SC-2"]),
            ],
        }
    )
    fixed, notes = corrected(PLAN, draft, _profile("with_tests"))
    assert (fixed.items[0].action, fixed.items[0].scenario_ids) == ("create", ("SC-1",))
    assert fixed.items[1] == draft.items[1]  # not a folder for specs: left to the checks
    assert len(notes) == 2


# ---- sent back by the reviewer ------------------------------------------------------------

COMMENT = "Put SC-2 in tests/login.spec.ts, no new spec"
MOVED = {
    **GOOD,
    "items": [
        *GOOD["items"][:-1],
        _item("extend", "spec", "tests/login.spec.ts", "Login", scenario_ids=["SC-2"]),
    ],
}
BAD = {**GOOD, "items": GOOD["items"][:1]}  # no spec item


def _sent_back(*answers: dict[str, Any]) -> tuple[Any, Any, WorkflowState]:
    profile = _profile("with_tests")
    first, _ = _node(profile, GOOD)
    node, model = _node(profile, *answers)
    decision = ApprovalDecision(
        approved=False, change_requested=True, reviewer="qa", comment=COMMENT
    )
    state = STATE.model_copy(
        update={
            "change_plan": first(STATE)["change_plan"],
            "change_plan_approval": decision,
            "change_plan_requests": ("an earlier one", COMMENT),
        }
    )
    return node, model, state


def test_a_plan_sent_back_is_corrected_from_the_one_reviewed() -> None:
    node, model, state = _sent_back(MOVED)
    update = node(state)
    text = str(model.calls[0][-1].content)
    assert "<previous_change_plan>" in text and "tests/login-errors.spec.ts" in text
    assert f"<review_comments>\n1. an earlier one\n2. {COMMENT}" in text
    assert "keep every item it does not concern" in text
    assert update["change_plan"].items[-1].path == "tests/login.spec.ts"
    assert update["change_plan_problem"] == ""


def test_the_same_plan_again_is_said_to_the_reviewer() -> None:
    node, _, state = _sent_back(GOOD)
    assert node(state)["change_plan_problem"] == "The agent answered with the same plan."


def test_a_correction_that_never_passes_keeps_the_plan_and_the_run() -> None:
    node, model, state = _sent_back(BAD, BAD)
    update = node(state)
    assert "change_plan" not in update and len(update["usage"]) == 2
    assert "scenarios with no spec item: SC-1, SC-2" in update["change_plan_problem"]
    assert "kept=previous_plan" in update["events"][0].detail
    assert "<review_comments>" in str(model.calls[-1][1].content)  # the retry has them too


def test_the_first_plan_has_no_review_blocks() -> None:
    node, model = _node(_profile("with_tests"), GOOD)
    node(STATE)
    assert "<review_comments>" not in str(model.calls[0][-1].content)
