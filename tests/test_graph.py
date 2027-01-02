import dataclasses
from typing import Any, get_args

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, GraphOutput
from pydantic import ValidationError

from agentic_qa.agents.stubs import Status, stub_nodes, stub_patch
from agentic_qa.config import Settings
from agentic_qa.graph import (
    Workflow,
    after_change_plan_approval,
    after_execution,
    after_heal_approval,
    after_repo_analysis,
    after_repo_changes_approval,
    after_repo_write,
    after_script_approval,
    after_self_healing,
    approve_scripts,
    build_graph,
    healable_tests,
    make_after_requirement,
    make_checkpointer,
    run_config,
)
from agentic_qa.state import (
    ApprovalDecision,
    AutomationTestCase,
    ChangeItem,
    ChangePlan,
    DroppedTest,
    ExecutionResult,
    FailureCategory,
    FailureDiagnosis,
    NodeEvent,
    OpenedPullRequest,
    Question,
    RepoChanges,
    RepoFileChange,
    RequirementSpec,
    TestOutcome,
    WorkflowState,
)

APPROVE = {"approved": True, "reviewer": "qa"}
REJECT = {"approved": False, "reviewer": "qa"}
HEAL = {"approved": False, "try_healing": True, "reviewer": "qa"}
CONFIG: RunnableConfig = {"configurable": {"thread_id": "run-1"}}

PREFIX = ["requirement", "test_design", "automation", "approve_scripts"]


def _start(graph: Workflow, config: RunnableConfig = CONFIG) -> GraphOutput[WorkflowState]:
    thread = str(config.get("configurable", {}).get("thread_id"))
    # A WorkflowState, not a dict: invoke's typed overloads accept only the state model.
    start = WorkflowState(run_id=thread, story_id="KAN-1", story="As a user I can log in")
    return graph.invoke(start, config, version="v2")


def _graph(
    statuses: list[Status],
    category: FailureCategory = "ui_drift",
    max_heal_rounds: int = 1,
    *,
    questions: list[list[Question]] | None = None,
    max_clarification_rounds: int = 1,
) -> Workflow:
    return build_graph(
        stub_nodes(statuses=statuses, category=category, questions=questions),
        checkpointer=make_checkpointer(),
        max_heal_rounds=max_heal_rounds,
        max_clarification_rounds=max_clarification_rounds,
    )


def _state(**kwargs: Any) -> WorkflowState:
    return WorkflowState.model_validate({"run_id": "r", "story_id": "K", "story": "s", **kwargs})


def _diag(category: str) -> FailureDiagnosis:
    return FailureDiagnosis.model_validate(
        {"test_id": "SC-1", "category": category, "root_cause": "r", "confidence": 0.9}
    )


# ---- routers (pure) ---------------------------------------------------------------------


def test_script_router_requires_explicit_approval() -> None:
    assert after_script_approval(_state()) == "rejected"  # no decision = not approved
    assert after_script_approval(_state(script_approval=REJECT)) == "rejected"
    assert after_script_approval(_state(script_approval=APPROVE)) == "execution"


def test_execution_router() -> None:
    passed = ExecutionResult(outcomes=(TestOutcome(test_id="a", status="passed", duration_ms=1),))
    failed = ExecutionResult(outcomes=(TestOutcome(test_id="a", status="failed", duration_ms=1),))
    assert after_execution(_state()) == "evaluation"
    assert after_execution(_state(execution=passed)) == "evaluation"
    assert after_execution(_state(execution=failed)) == "failure_analysis"


@pytest.mark.parametrize("category", get_args(FailureCategory))
def test_only_healable_categories_are_offered_a_repair(category: str) -> None:
    expected = ["SC-1"] if category in {"locator_issue", "ui_drift"} else []
    assert healable_tests(_state(diagnoses=[_diag(category)]), 3) == expected


def test_the_heal_limit_ends_the_offer() -> None:
    drift = [_diag("ui_drift")]
    assert healable_tests(_state(diagnoses=drift), 0) == []
    assert healable_tests(_state(diagnoses=drift, heal_rounds=1), 2) == ["SC-1"]
    assert healable_tests(_state(diagnoses=drift, heal_rounds=2), 2) == []


@pytest.mark.parametrize(
    ("update", "offered"),
    [
        ({}, True),
        ({"confidence": 0.69}, False),  # D40: below APP_HEAL_MIN_CONFIDENCE
        ({"grounded": False}, False),  # D40: evidence not quoted
        ({"heal_blocked": "no element with role 'alert'"}, False),
    ],
)
def test_only_confident_grounded_diagnoses_are_healed(
    update: dict[str, object], offered: bool
) -> None:
    d = _diag("ui_drift").model_copy(update=update)
    assert bool(healable_tests(_state(diagnoses=[_diag("product_bug"), d]), 1, 0.7)) is offered


def test_self_healing_and_heal_approval_routers() -> None:
    patch = stub_patch("SC-1")
    assert after_self_healing(_state()) == "review_failures"
    assert after_self_healing(_state(patches=[patch])) == "approve_heal"
    assert after_heal_approval(_state()) == "review_failures"
    assert after_heal_approval(_state(heal_approval=REJECT)) == "review_failures"
    assert after_heal_approval(_state(heal_approval=APPROVE)) == "execution"


# ---- full walks through the stub graph --------------------------------------------------


@pytest.mark.parametrize(
    ("statuses", "category", "answers", "path"),
    [
        pytest.param(
            ["passed"],
            "ui_drift",
            [APPROVE],
            [*PREFIX, "execution", "evaluation"],
            id="approve-pass",
        ),
        pytest.param(["passed"], "ui_drift", [REJECT], PREFIX, id="reject-scripts-ends"),
        pytest.param(
            ["failed", "passed"],
            "ui_drift",
            [APPROVE, HEAL, APPROVE],
            [
                *PREFIX,
                "execution",
                "failure_analysis",
                "review_failures",  # D117: a person decides whether to try a repair
                "self_healing",
                "approve_heal",
                "apply_heal",  # code writes the approved patch, then run N+1
                "execution",
                "evaluation",
            ],
            id="heal-then-pass",
        ),
        pytest.param(
            ["failed", "failed"],
            "locator_issue",
            [APPROVE, HEAL, APPROVE, APPROVE],
            [
                *PREFIX,
                "execution",
                "failure_analysis",
                "review_failures",
                "self_healing",
                "approve_heal",
                "apply_heal",  # code writes the approved patch, then run N+1
                "execution",
                "failure_analysis",
                "review_failures",  # still red: go on (or send the tests back)
                "evaluation",
            ],
            id="still-failing-after-heal-stops-at-limit",
        ),
        pytest.param(
            ["failed"],
            "product_bug",
            [APPROVE, APPROVE],
            [*PREFIX, "execution", "failure_analysis", "review_failures", "evaluation"],
            id="product-bug-never-healed",
        ),
        pytest.param(
            ["failed"],
            "ui_drift",
            [APPROVE, HEAL, REJECT, APPROVE],
            [
                *PREFIX,
                "execution",
                "failure_analysis",
                "review_failures",
                "self_healing",
                "approve_heal",
                "review_failures",
                "evaluation",
            ],
            id="heal-rejected-no-rerun",
        ),
    ],
)
def test_workflow_paths(
    statuses: list[Status],
    category: FailureCategory,
    answers: list[dict[str, Any]],
    path: list[str],
) -> None:
    graph = _graph(statuses, category)
    out = _start(graph)
    for answer in answers:
        assert out.interrupts, "expected the graph to wait for a human"
        out = graph.invoke(Command(resume=answer), CONFIG, version="v2")
    assert not out.interrupts
    assert [e.node for e in out.value.events] == path


def test_graph_pauses_before_execution() -> None:
    graph = _graph(["passed"])
    out = _start(graph)
    assert len(out.interrupts) == 1
    payload = out.interrupts[0].value
    assert payload["kind"] == "approve_scripts"
    assert payload["scripts"] == ["sc-1-valid-login.spec.ts"]
    assert out.value.execution is None  # nothing ran yet
    assert graph.get_state(CONFIG).next == ("approve_scripts",)


def test_rejected_scripts_never_execute() -> None:
    graph = _graph(["passed"])
    _start(graph)
    out = graph.invoke(Command(resume=REJECT), CONFIG, version="v2")
    assert out.value.execution is None
    assert out.value.quality is None
    assert out.value.script_approval == ApprovalDecision(approved=False, reviewer="qa")


def test_heal_rejected_records_rounds_and_no_rerun() -> None:
    graph = _graph(["failed"])  # a second execution would raise StopIteration
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert out.interrupts[0].value["healable"]
    out = graph.invoke(Command(resume=HEAL), CONFIG, version="v2")
    assert out.interrupts[0].value["kind"] == "approve_heal"
    out = graph.invoke(Command(resume=REJECT), CONFIG, version="v2")
    assert out.value.heal_rounds == 1
    assert out.value.heal_approval is not None
    assert out.value.heal_approval.approved is False


def test_max_heal_rounds_zero_never_heals() -> None:
    graph = _graph(["failed"], "ui_drift", max_heal_rounds=0)
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert out.interrupts[0].value["kind"] == "review_failures"
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert not out.interrupts
    assert out.value.patches == ()
    assert [e.node for e in out.value.events][-3:] == [
        "failure_analysis",
        "review_failures",
        "evaluation",
    ]


def test_invalid_resume_is_rejected_and_can_be_answered_again() -> None:
    graph = _graph(["passed"])
    _start(graph)
    with pytest.raises(ValidationError):
        graph.invoke(Command(resume={"approved": "maybe"}), CONFIG, version="v2")
    with pytest.raises(ValidationError):  # reviewer is required
        graph.invoke(Command(resume={"approved": True}), CONFIG, version="v2")
    assert graph.get_state(CONFIG).next == ("approve_scripts",)  # still waiting
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert out.value.script_approval is not None
    assert out.value.script_approval.reviewer == "qa"


def test_threads_are_independent() -> None:
    graph = _graph(["passed", "passed"])
    other: RunnableConfig = {"configurable": {"thread_id": "run-2"}}
    _start(graph)
    _start(graph, other)
    graph.invoke(Command(resume=REJECT), CONFIG, version="v2")
    assert graph.get_state(other).next == ("approve_scripts",)
    out = graph.invoke(Command(resume=APPROVE), other, version="v2")
    assert [e.node for e in out.value.events][-1] == "evaluation"


def test_checkpoint_restores_typed_models() -> None:
    graph = _graph(["passed"])
    _start(graph)
    saved = graph.get_state(CONFIG).values
    assert saved["requirement"].acceptance_criteria[0].id == "AC-1"  # a model, not a dict


def test_run_config_uses_settings() -> None:
    config = run_config("abc", Settings())
    assert config.get("configurable") == {"thread_id": "abc"}
    assert config.get("recursion_limit") == 40


# ---- requirement clarification gate (Step 3) ----------------------------------------------

LOCK = Question(text="How many failed attempts lock the account?", blocking=True)
TEXT = Question(text="Is the error message text fixed?", blocking=True)
NICE = Question(text="Is 'remember me' in scope?", blocking=False)


def _answer(text: str) -> dict[str, str]:
    return {"answer": text, "reviewer": "qa"}


def _spec(*questions: Question) -> RequirementSpec:
    return RequirementSpec.model_validate(
        {
            "story_id": "K",
            "title": "t",
            "acceptance_criteria": [{"id": "AC-1", "text": "x"}],
            "questions": [q.model_dump() for q in questions],
        }
    )


def test_requirement_router() -> None:
    route = make_after_requirement(max_rounds=1)
    assert route(_state()) == "test_design"
    assert route(_state(requirement=_spec(NICE))) == "test_design"  # non-blocking: continue
    assert route(_state(requirement=_spec(LOCK))) == "clarify_requirement"
    assert route(_state(requirement=_spec(LOCK), clarification_rounds=1)) == ("needs_clarification")
    assert make_after_requirement(0)(_state(requirement=_spec(LOCK))) == "needs_clarification"


def test_non_blocking_question_never_interrupts() -> None:
    graph = _graph(["passed"], questions=[[NICE]])
    out = _start(graph)
    assert out.interrupts[0].value["kind"] == "approve_scripts"


def test_blocking_questions_are_asked_one_by_one_then_requirement_reruns() -> None:
    graph = _graph(["passed"], questions=[[LOCK, TEXT, NICE], []])
    out = _start(graph)
    first = out.interrupts[0].value
    assert (first["kind"], first["question"], first["index"], first["total"]) == (
        "clarify_requirement",
        LOCK.text,
        1,
        2,
    )
    out = graph.invoke(Command(resume=_answer("3 attempts")), CONFIG, version="v2")
    assert (out.interrupts[0].value["question"], out.interrupts[0].value["index"]) == (TEXT.text, 2)
    out = graph.invoke(Command(resume=_answer("Invalid credentials")), CONFIG, version="v2")
    assert out.interrupts[0].value["kind"] == "approve_scripts"
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")

    state = out.value
    assert [e.node for e in state.events][:6] == [
        "requirement",
        "clarify_requirement",
        "requirement",
        "test_design",
        "automation",
        "approve_scripts",
    ]
    assert [(c.question, c.answer, c.reviewer) for c in state.clarifications] == [
        (LOCK.text, "3 attempts", "qa"),
        (TEXT.text, "Invalid credentials", "qa"),
    ]
    assert state.clarification_rounds == 1


@pytest.mark.parametrize(
    "bad",
    [{"answer": "", "reviewer": "qa"}, {"answer": "x"}, {"answer": "x" * 501, "reviewer": "q"}],
)
def test_invalid_answer_is_rejected_and_not_saved(bad: dict[str, str]) -> None:
    graph = _graph(["passed"], questions=[[LOCK], []])
    _start(graph)
    with pytest.raises(ValidationError):
        graph.invoke(Command(resume=bad), CONFIG, version="v2")
    assert graph.get_state(CONFIG).next == ("clarify_requirement",)  # still waiting
    out = graph.invoke(Command(resume=_answer("3 attempts")), CONFIG, version="v2")
    assert out.interrupts[0].value["kind"] == "approve_scripts"
    assert out.value.clarifications[0].answer == "3 attempts"  # the bad value never stuck


def test_still_blocked_after_the_limit_ends_the_run() -> None:
    graph = _graph(["passed"], questions=[[LOCK], [LOCK]])
    _start(graph)
    out = graph.invoke(Command(resume=_answer("not sure")), CONFIG, version="v2")
    assert not out.interrupts
    assert [e.node for e in out.value.events] == [
        "requirement",
        "clarify_requirement",
        "requirement",
    ]
    assert out.value.plan is None and out.value.execution is None


def test_zero_clarification_rounds_never_asks() -> None:
    graph = _graph(["passed"], questions=[[LOCK]], max_clarification_rounds=0)
    out = _start(graph)
    assert not out.interrupts
    assert [e.node for e in out.value.events] == ["requirement"]


# ---- Step 6: async node (D21) -----------------------------------------------------------


async def test_an_async_automation_node_runs_under_ainvoke_with_sync_nodes() -> None:
    from dataclasses import replace

    from agentic_qa.state import GeneratedScript, NodeEvent, ToolCall

    async def automation(state: WorkflowState) -> dict[str, Any]:
        script = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code="// x")
        call = ToolCall(name="browser_snapshot", args="{}", result_excerpt="### Page")
        return {
            "scripts": (script,),
            "tool_calls": [call],
            "events": [NodeEvent(node="automation", detail="async")],
        }

    nodes = replace(stub_nodes(statuses=["passed"]), automation=automation)
    graph = build_graph(
        nodes, checkpointer=make_checkpointer(), max_heal_rounds=1, max_clarification_rounds=1
    )
    start = WorkflowState(run_id="run-1", story_id="KAN-1", story="s")
    out = await graph.ainvoke(start, CONFIG, version="v2")
    assert out.interrupts[0].value["scripts"] == ["sc-1.spec.ts"]  # paused at approval
    out = await graph.ainvoke(Command(resume=APPROVE), CONFIG, version="v2")
    final: WorkflowState = out.value
    assert [e.node for e in final.events] == [*PREFIX, "execution", "evaluation"]
    assert [c.name for c in final.tool_calls] == ["browser_snapshot"]  # restored from checkpoint


# ---- automation repo analysis: test_design -> repo_analysis -> approve_change_plan --------

CHANGE_PLAN = ChangePlan(
    story_id="KAN-1",
    repo_url="https://github.com/adarsha89/team-tests.git",
    repo_commit="c" * 40,
    repo_kind="has_tests",
    items=(
        ChangeItem(
            action="reuse",
            kind="page_object",
            path="pages/login.page.ts",
            symbol="LoginPage",
            scenario_ids=("SC-1",),
            reason="it has the login form",
        ),
    ),
    conventions="extend BasePage",
)


def _analyzing_graph() -> Workflow:
    def repo_analysis(state: WorkflowState) -> dict[str, Any]:
        return {"change_plan": CHANGE_PLAN}

    nodes = dataclasses.replace(stub_nodes(statuses=["passed"]), repo_analysis=repo_analysis)
    return build_graph(
        nodes, checkpointer=make_checkpointer(), max_heal_rounds=1, max_clarification_rounds=1
    )


def test_repo_analysis_is_off_by_default() -> None:
    assert after_repo_analysis(_state()) == "automation"
    out = _start(_graph(["passed"]))
    assert out.interrupts[0].value["kind"] == "approve_scripts"  # no change-plan gate


def test_a_change_plan_pauses_for_approval_before_automation() -> None:
    graph = _analyzing_graph()
    out = _start(graph)
    payload = out.interrupts[0].value
    assert payload["kind"] == "approve_change_plan"
    assert (
        payload["repo"] == f"https://github.com/adarsha89/team-tests.git @ {'c' * 12} (has_tests)"
    )
    assert payload["items"][0]["path"] == "pages/login.page.ts"
    assert payload["story_tag"] == f"@{CHANGE_PLAN.story_id}"  # code, not the model
    assert out.value.scripts == ()  # nothing written yet


def test_a_rejected_change_plan_writes_no_tests() -> None:
    graph = _analyzing_graph()
    _start(graph)
    out = graph.invoke(Command(resume=REJECT), CONFIG, version="v2")
    assert out.interrupts == ()
    assert out.value.scripts == () and out.value.change_plan_approval is not None
    assert after_change_plan_approval(out.value) == "rejected"


def test_an_approved_change_plan_goes_on_to_automation() -> None:
    graph = _analyzing_graph()
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert out.interrupts[0].value["kind"] == "approve_scripts"
    assert out.value.scripts  # the automation (stub) ran
    assert graph.get_state(CONFIG).values["change_plan"] == CHANGE_PLAN  # survives checkpoints


def _change(comment: str) -> dict[str, Any]:
    return {"approved": False, "change_requested": True, "reviewer": "qa", "comment": comment}


def test_a_change_plan_goes_back_with_a_comment_twice_at_most() -> None:
    graph = _analyzing_graph()
    first = _start(graph).interrupts[0].value
    assert (first["changes_left"], first["change_requests"]) == (2, [])
    assert [s["id"] for s in first["scenarios"]] and first["scenarios"][0]["steps"]
    for left, comment in ((1, "use login.spec.ts"), (0, "no new page object")):
        out = graph.invoke(Command(resume=_change(comment)), CONFIG, version="v2")
        again = out.interrupts[0].value
        assert again["kind"] == "approve_change_plan" and out.value.scripts == ()
        assert (again["changes_left"], again["change_requests"][-1]) == (left, comment)
    # a third one, which the API refuses first, ends the run as a rejection
    third = graph.invoke(Command(resume=_change("more")), CONFIG, version="v2")
    assert third.interrupts == () and third.value.scripts == ()
    assert len(third.value.change_plan_requests) == 2


@pytest.mark.parametrize(("answer", "goes_on"), [(APPROVE, True), (REJECT, False)])
def test_a_corrected_change_plan_is_approved_or_rejected(answer: Any, goes_on: bool) -> None:
    graph = _analyzing_graph()
    _start(graph)
    graph.invoke(Command(resume=_change("use login.spec.ts")), CONFIG, version="v2")
    out = graph.invoke(Command(resume=answer), CONFIG, version="v2")
    assert bool(out.interrupts) is goes_on and bool(out.value.scripts) is goes_on
    if goes_on:  # the tests keep their own two change requests
        assert out.interrupts[0].value["changes_left"] == 2


def test_a_state_saved_before_change_requests_still_loads() -> None:
    old = _state().model_dump(exclude={"change_plan_requests", "change_plan_problem"})
    assert WorkflowState.model_validate(old).change_plan_requests == ()


REPO_CHANGES = RepoChanges(
    repo_commit="c" * 40,
    branch="agentic-qa/kan-1-0123abcd",
    files=(
        RepoFileChange(
            path="tests/login.spec.ts",
            action="extend",
            content="x",
            sha256="a" * 64,
            base_sha256="b" * 64,
            added=3,
            removed=0,
        ),
    ),
    diff="--- a/tests/login.spec.ts\n+++ b/tests/login.spec.ts\n",
)


def _writing_graph() -> Workflow:
    def repo_write(state: WorkflowState) -> dict[str, Any]:
        return {"repo_changes": REPO_CHANGES}

    def apply_repo_changes(state: WorkflowState) -> dict[str, Any]:
        return {"events": [NodeEvent(node="apply_repo_changes", detail="written")]}

    nodes = dataclasses.replace(
        stub_nodes(statuses=["passed"]),
        repo_write=repo_write,
        apply_repo_changes=apply_repo_changes,
    )
    return build_graph(
        nodes, checkpointer=make_checkpointer(), max_heal_rounds=1, max_clarification_rounds=1
    )


def test_repo_write_is_off_by_default() -> None:
    assert after_repo_write(_state()) == "draft_defects"
    graph = _graph(["passed"])
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert out.interrupts == ()  # no repo-changes gate after a green run
    assert "repo_write" not in [e.node for e in out.value.events]


def test_repo_changes_pause_after_evaluation_with_the_diff() -> None:
    graph = _writing_graph()
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")  # the scripts
    payload = out.interrupts[0].value
    assert payload["kind"] == "approve_repo_changes"
    assert payload["branch"] == "agentic-qa/kan-1-0123abcd"
    assert "pull_request" not in payload  # no draft opened: nothing on GitHub yet
    assert payload["files"] == [
        {"path": "tests/login.spec.ts", "action": "extend", "added": 3, "removed": 0}
    ]
    assert payload["diff"].startswith("--- a/tests/login.spec.ts")
    assert [e.node for e in out.value.events][-1] == "evaluation"


def test_approved_repo_changes_are_applied_then_the_run_finishes() -> None:
    graph = _writing_graph()
    _start(graph)
    graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")  # the repo changes
    assert out.interrupts == ()
    assert [e.node for e in out.value.events][-2:] == ["approve_repo_changes", "apply_repo_changes"]


def test_rejected_repo_changes_write_nothing() -> None:
    graph = _writing_graph()
    _start(graph)
    graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    out = graph.invoke(Command(resume=REJECT), CONFIG, version="v2")
    assert out.interrupts == ()
    assert "apply_repo_changes" not in [e.node for e in out.value.events]
    assert after_repo_changes_approval(out.value) == "draft_defects"


DRAFT_PR = OpenedPullRequest(
    url="https://github.com/acme/tests/pull/7",
    number=7,
    branch="agentic-qa/kan-1-0123abcd",
    commit="d" * 40,
    title="Tests for KAN-1",
    draft=True,
)


def _drafting_graph() -> Workflow:
    """Server mode: the changes open as a draft pull request before their review."""

    def open_pull_request(state: WorkflowState) -> dict[str, Any]:
        return {"pull_request": DRAFT_PR}

    def settle_pull_request(state: WorkflowState) -> dict[str, Any]:
        approved = state.repo_changes_approval is not None and state.repo_changes_approval.approved
        pr = DRAFT_PR.model_copy(update={"state": "ready" if approved else "closed"})
        return {
            "pull_request": pr,
            "events": [NodeEvent(node="settle_pull_request", detail=pr.state)],
        }

    def repo_write(state: WorkflowState) -> dict[str, Any]:
        return {"repo_changes": REPO_CHANGES}

    def apply_repo_changes(state: WorkflowState) -> dict[str, Any]:
        return {"events": [NodeEvent(node="apply_repo_changes", detail="written")]}

    nodes = dataclasses.replace(
        stub_nodes(statuses=["passed"]),
        repo_write=repo_write,
        apply_repo_changes=apply_repo_changes,
        open_pull_request=open_pull_request,
        settle_pull_request=settle_pull_request,
    )
    return build_graph(
        nodes, checkpointer=make_checkpointer(), max_heal_rounds=1, max_clarification_rounds=1
    )


def test_the_repo_changes_review_shows_the_draft_pull_request() -> None:
    graph = _drafting_graph()
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")  # the scripts
    payload = out.interrupts[0].value
    assert payload["kind"] == "approve_repo_changes"
    assert payload["pull_request"] == {
        "url": DRAFT_PR.url,
        "title": "Tests for KAN-1",
        "draft": True,
    }


@pytest.mark.parametrize(
    ("answer", "state", "applied"), [(True, "ready", True), (False, "closed", False)]
)
def test_the_decision_settles_the_draft_before_anything_is_written(
    answer: bool, state: str, applied: bool
) -> None:
    graph = _drafting_graph()
    _start(graph)
    graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    out = graph.invoke(Command(resume=APPROVE if answer else REJECT), CONFIG, version="v2")
    assert out.interrupts == ()
    nodes = [e.node for e in out.value.events]
    assert nodes.index("settle_pull_request") == nodes.index("approve_repo_changes") + 1
    assert ("apply_repo_changes" in nodes) is applied
    assert out.value.pull_request is not None and out.value.pull_request.state == state


# ---- entry="execution": start at the approval in front of execution (--execute) ----------


def _executing_graph(statuses: list[Status]) -> Workflow:
    return build_graph(
        stub_nodes(statuses=statuses),
        checkpointer=make_checkpointer(),
        max_heal_rounds=1,
        max_clarification_rounds=1,
        entry="execution",
    )


def test_execution_entry_asks_for_approval_first() -> None:
    graph = _executing_graph(["passed"])
    out = _start(graph)
    assert out.interrupts[0].value["kind"] == "approve_scripts"
    assert out.value.requirement is None and out.value.plan is None  # never ran
    assert out.value.execution is None


def test_execution_entry_runs_the_rest_of_the_workflow() -> None:
    graph = _executing_graph(["failed", "passed"])
    _start(graph)
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")  # scripts
    out = graph.invoke(Command(resume=HEAL), CONFIG, version="v2")  # the failed run
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")  # heal
    assert not out.interrupts
    assert [e.node for e in out.value.events] == [
        "approve_scripts",
        "execution",
        "failure_analysis",
        "review_failures",
        "self_healing",
        "approve_heal",
        "apply_heal",
        "execution",
        "evaluation",
    ]


def test_execution_entry_rejected_runs_nothing() -> None:
    graph = _executing_graph(["passed"])
    _start(graph)
    out = graph.invoke(Command(resume=REJECT), CONFIG, version="v2")
    assert out.value.execution is None
    assert [e.node for e in out.value.events] == ["approve_scripts"]


# ---- "Review the tests": send them back with a comment, twice at most (2026-12-17) --------

CHANGE = {"approved": False, "reviewer": "qa", "change_requested": True, "comment": "use the menu"}


def test_the_tests_can_be_sent_back_twice_then_only_approved_or_rejected() -> None:
    graph = _graph(["passed"])
    first = _start(graph).interrupts[0].value
    assert (first["changes_left"], first["change_requests"]) == (2, [])

    out = graph.invoke(Command(resume=CHANGE), CONFIG, version="v2")
    again = out.interrupts[0].value
    assert again["kind"] == "approve_scripts" and out.value.execution is None
    assert (again["changes_left"], again["change_requests"]) == (1, ["use the menu"])

    out = graph.invoke(
        Command(resume={**CHANGE, "comment": " check the price "}), CONFIG, version="v2"
    )
    last = out.interrupts[0].value
    assert (last["changes_left"], last["change_requests"]) == (
        0,
        ["use the menu", "check the price"],
    )
    assert [e.node for e in out.value.events].count("automation") == 3

    # none left: the API refuses it; were it sent anyway, it is a rejection, not a rewrite
    out = graph.invoke(Command(resume={**CHANGE, "comment": "a third"}), CONFIG, version="v2")
    assert out.interrupts == () and out.value.execution is None
    assert out.value.script_change_requests == ("use the menu", "check the price")
    assert [e.node for e in out.value.events].count("automation") == 3


def test_approving_after_a_change_request_runs_the_rewritten_tests() -> None:
    graph = _graph(["passed"])
    _start(graph)
    graph.invoke(Command(resume=CHANGE), CONFIG, version="v2")
    out = graph.invoke(Command(resume=APPROVE), CONFIG, version="v2")
    assert out.value.execution is not None
    assert [e.detail for e in out.value.events if e.node == "approve_scripts"] == [
        "changes_requested=1",
        "approved=True",
    ]


@pytest.mark.parametrize(
    "bad",
    [{**CHANGE, "approved": True}, {**CHANGE, "comment": "  "}],
    ids=["approved", "no comment"],
)
def test_a_change_request_is_no_approval_and_says_what_to_change(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ApprovalDecision.model_validate(bad)


def test_the_test_review_shows_where_the_app_contradicts_the_story() -> None:
    from agentic_qa.state import ExpectationMismatch

    seen = ExpectationMismatch(scenario_id="SC-3", expected="$5.99", observed="$9.99")
    start = WorkflowState(
        run_id="run-1", story_id="KAN-1", story="s", expectation_mismatches=(seen,)
    )
    out = _graph(["passed"]).invoke(start, CONFIG, version="v2")
    assert out.interrupts[0].value["mismatches"] == [seen.model_dump()]
    assert _start(_graph(["passed"])).interrupts[0].value["mismatches"] == []


def test_the_reviewer_sees_which_planned_tests_are_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dict[str, Any]] = []

    def answer(payload: dict[str, Any], **_: Any) -> ApprovalDecision:
        asked.append(payload)
        return ApprovalDecision(approved=True, reviewer="qa")

    monkeypatch.setattr("agentic_qa.graph.interrupt", answer)
    missing = {
        "scenario_id": "SC-2",
        "stage": "write",
        "title": "Cancel",
        "reason": "after 5 tries: no check",
    }
    state = WorkflowState(
        run_id="r", story_id="KAN-1", story="s", dropped_tests=(DroppedTest(**missing),)
    )
    approve_scripts(state)
    assert asked[0]["dropped_tests"] == [missing]


def test_the_reviewer_sees_which_test_case_skips_a_page(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dict[str, Any]] = []

    def answer(payload: dict[str, Any], **_: Any) -> ApprovalDecision:
        asked.append(payload)
        return ApprovalDecision(approved=True, reviewer="qa")

    monkeypatch.setattr("agentic_qa.graph.interrupt", answer)
    right = AutomationTestCase(scenario_id="SC-1", title="t", description="d", steps=("s",))
    skips = right.model_copy(update={"scenario_id": "SC-2", "step_problems": ("Step 3 uses ...",)})
    approve_scripts(
        WorkflowState(run_id="r", story_id="KAN-1", story="s", test_cases=(right, skips))
    )
    assert asked[0]["step_problems"] == [{"scenario_id": "SC-2", "problems": ["Step 3 uses ..."]}]
