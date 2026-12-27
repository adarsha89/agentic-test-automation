import inspect
from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

import agentic_qa.state as state_module
from agentic_qa.automation.pages import render_locator
from agentic_qa.state import (
    STATE_TYPES,
    AcceptanceCriterion,
    AutomationDraft,
    ClarificationAnswer,
    ExecutionResult,
    FailureCategory,
    FailureDiagnosis,
    GeneratedPage,
    GeneratedScript,
    HostedLocatorSpec,
    LocatorSpec,
    ModelUsage,
    OllamaAutomationDraft,
    OllamaPageModel,
    Question,
    RequirementDraft,
    RequirementSpec,
    Scenario,
    ScenarioDraft,
    ScriptDraft,
    TestDesignDraft,
    TestOutcome,
    TestPlan,
    ToolCall,
    WorkflowState,
)
from tests.data.generated_specs import LOGIN_PAGE_DATA


def test_every_model_is_allow_listed_for_checkpoints() -> None:
    defined = {
        obj
        for _, obj in inspect.getmembers(state_module, inspect.isclass)
        if issubclass(obj, BaseModel)
        and obj.__module__ == state_module.__name__
        and obj is not state_module.Artifact  # abstract base: never stored itself
        and obj not in state_module.ANSWER_FORMATS  # converted by to_draft(), never stored
    }
    assert defined == set(STATE_TYPES)


@pytest.mark.parametrize("bad_id", ["AC1", "ac-1", "AC-", "AC-1 ", "SC-1"])
def test_acceptance_criterion_id_format(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        AcceptanceCriterion(id=bad_id, text="x")


_STEPS = {"steps": ("s",), "expected": ("e",)}  # valid, so each case fails for ITS reason


def test_scenario_id_format_and_traceability() -> None:
    with pytest.raises(ValidationError):
        Scenario(id="AC-1", title="x", kind="positive", criterion_ids=("AC-1",), **_STEPS)
    with pytest.raises(ValidationError):  # a scenario must trace to at least one AC
        Scenario(id="SC-1", title="x", kind="positive", criterion_ids=(), **_STEPS)
    with pytest.raises(ValidationError):  # D17: a scenario needs steps and expected results
        Scenario.model_validate(
            {"id": "SC-1", "title": "x", "kind": "positive", "criterion_ids": ["AC-1"]}
        )


def test_requirement_needs_a_criterion() -> None:
    with pytest.raises(ValidationError):
        RequirementSpec(story_id="KAN-1", title="t", acceptance_criteria=())


@pytest.mark.parametrize(
    "path",
    ["../x.spec.ts", "a/b.spec.ts", "/abs.spec.ts", "Login.spec.ts", "x.spec.js", "x.ts"],
)
def test_script_path_is_a_bare_spec_file_name(path: str) -> None:
    with pytest.raises(ValidationError):
        GeneratedScript(path=path, scenario_ids=("SC-1",), code="")


def test_script_path_valid() -> None:
    assert GeneratedScript(path="sc-1-login.spec.ts", scenario_ids=("SC-1",), code="").path


@pytest.mark.parametrize("confidence", [-0.1, 1.5])
def test_confidence_bounds(confidence: float) -> None:
    with pytest.raises(ValidationError):
        FailureDiagnosis(test_id="t", category="ui_drift", root_cause="r", confidence=confidence)


def test_unknown_field_is_rejected() -> None:
    data: dict[str, Any] = {"id": "AC-1", "text": "x", "priority": "high"}
    with pytest.raises(ValidationError):
        AcceptanceCriterion.model_validate(data)


def test_artifacts_are_frozen() -> None:
    ac = AcceptanceCriterion(id="AC-1", text="x")
    with pytest.raises(ValidationError):
        ac.text = "changed"  # type: ignore[misc]  # mypy agrees: that is the point


@pytest.mark.parametrize("category", get_args(FailureCategory))
def test_only_locator_and_ui_drift_are_healable(category: str) -> None:
    diagnosis = FailureDiagnosis.model_validate(
        {"test_id": "t", "category": category, "root_cause": "r", "confidence": 0.9}
    )
    assert diagnosis.healable is (category in {"locator_issue", "ui_drift"})


def test_execution_failed_counts_failed_and_timed_out() -> None:
    result = ExecutionResult(
        outcomes=(
            TestOutcome(test_id="a", status="passed", duration_ms=1),
            TestOutcome(test_id="b", status="failed", duration_ms=1),
            TestOutcome(test_id="c", status="timedOut", duration_ms=1),
            TestOutcome(test_id="d", status="skipped", duration_ms=0),
        )
    )
    assert [o.test_id for o in result.failed] == ["b", "c"]


def test_workflow_state_minimal_and_extra_forbidden() -> None:
    s = WorkflowState(run_id="r", story_id="KAN-1", story="s")
    assert s.events == []
    assert s.heal_rounds == 0
    with pytest.raises(ValidationError):
        WorkflowState.model_validate({"run_id": "r", "story_id": "K", "story": "s", "x": 1})


# ---- Step 3 models ------------------------------------------------------------------------


def test_requirement_draft_needs_actor_and_criterion() -> None:
    with pytest.raises(ValidationError):
        RequirementDraft(title="t", actors=(), acceptance_criteria=("x",))
    with pytest.raises(ValidationError):
        RequirementDraft(title="t", actors=("u",), acceptance_criteria=())
    with pytest.raises(ValidationError):  # max 12 criteria, the largest max_criteria choice
        RequirementDraft(title="t", actors=("u",), acceptance_criteria=tuple("x" * 13))


def test_blocking_questions() -> None:
    spec = RequirementSpec(
        story_id="K",
        title="t",
        acceptance_criteria=(AcceptanceCriterion(id="AC-1", text="x"),),
        questions=(Question(text="a", blocking=True), Question(text="b", blocking=False)),
    )
    assert [q.text for q in spec.blocking_questions] == ["a"]


@pytest.mark.parametrize(
    "data",
    [{"answer": "", "reviewer": "qa"}, {"answer": "x", "reviewer": ""}, {"answer": "x" * 501}],
)
def test_clarification_answer_validation(data: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ClarificationAnswer.model_validate(data)


def test_model_usage_bounds() -> None:
    with pytest.raises(ValidationError):
        ModelUsage(node="n", prompt_version="p", input_tokens=-1, output_tokens=0)
    assert ModelUsage(node="n", prompt_version="p", input_tokens=1, output_tokens=1).load_ms is None


# ---- Step 4 models ------------------------------------------------------------------------

_DRAFT: dict[str, Any] = {
    "title": "t",
    "kind": "positive",
    "relative_priority": 1,
    "criterion_ids": ["AC-1"],
    "steps": ["  open the page  "],
    "expected": ["shown"],
}


@pytest.mark.parametrize(
    "change",
    [
        {"criterion_ids": ["criterion 1"]},  # not an AC id
        {"criterion_ids": []},
        {"steps": []},
        {"steps": ["   "]},  # blank after stripping
        {"steps": ["x"] * 13},  # bounded
        {"expected": ["x" * 201]},  # one line is bounded
        {"kind": "smoke"},
        {"relative_priority": 0},
        {"relative_priority": "high"},
        {"id": "SC-1"},  # the model never sends ids (extra="forbid")
    ],
)
def test_scenario_draft_validation(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScenarioDraft.model_validate({**_DRAFT, **change})


def test_scenario_draft_strips_lines() -> None:
    assert ScenarioDraft.model_validate(_DRAFT).steps == ("open the page",)


def test_test_design_draft_bounds() -> None:
    with pytest.raises(ValidationError):
        TestDesignDraft(scenarios=())
    with pytest.raises(ValidationError):
        TestDesignDraft.model_validate({"scenarios": [_DRAFT] * 21})


def test_plan_needs_story_id_and_scenarios() -> None:
    with pytest.raises(ValidationError):
        TestPlan.model_validate({"scenarios": []})


# ---- Step 6 models -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        {"scenario_id": "SC-1", "code": ""},  # empty code
        {"scenario_id": "sc-1", "code": "x"},  # id pattern
        {"scenario_id": "SC-1", "code": "x" * 8001},  # too long for a prompt or a review
        {"scenario_id": "SC-1", "code": "x", "path": "../a.spec.ts"},  # model can't pick a path
    ],
)
def test_script_draft_validation(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScriptDraft.model_validate(data)


def test_automation_draft_bounds() -> None:
    with pytest.raises(ValidationError):
        AutomationDraft.model_validate({"pages": [LOGIN_PAGE_DATA], "scripts": []})
    with pytest.raises(ValidationError):  # POM: page objects are required (v1 drafts fail)
        AutomationDraft.model_validate(
            {"pages": [], "scripts": [{"scenario_id": "SC-1", "code": "x"}]}
        )


@pytest.mark.parametrize(
    "path", ["login.page.ts", "pages/../x.page.ts", "pages/a/b.page.ts", "pages/X.page.ts"]
)
def test_generated_page_path_stays_in_pages(path: str) -> None:
    with pytest.raises(ValidationError):
        GeneratedPage.model_validate({"path": path, "model": LOGIN_PAGE_DATA, "code": ""})


@pytest.mark.parametrize("path", ["../x.spec.ts", "a/b.spec.ts", "SC-1.spec.ts", "a.ts"])
def test_generated_script_path_is_a_bare_spec_name(path: str) -> None:
    with pytest.raises(ValidationError):
        GeneratedScript(path=path, scenario_ids=("SC-1",), code="")


def test_tool_call_excerpt_is_bounded() -> None:
    with pytest.raises(ValidationError):
        ToolCall(name="browser_snapshot", args="{}", result_excerpt="x" * 501)


def test_diagnosis_draft_is_bounded() -> None:
    from agentic_qa.state import DiagnosisDraft

    ok = {
        "category": "ui_drift",
        "root_cause": "r",
        "evidence": [" a quote "],
        "suggested_fix": "f",
        "confidence": 0.5,
    }
    assert DiagnosisDraft.model_validate(ok).evidence == ("a quote",)  # stripped
    bad: dict[str, Any]
    for bad in (
        {"evidence": []},  # at least one quote (D36)
        {"evidence": ["q"] * 6},
        {"evidence": [" "]},
        {"category": "flaky"},
        {"confidence": 1.5},
        {"test_id": "SC-1"},  # code adds the id, not the model (extra=forbid)
    ):
        with pytest.raises(ValidationError):
            DiagnosisDraft.model_validate({**ok, **bad})


def test_failure_diagnosis_defaults_keep_step_2_callers_working() -> None:
    d = FailureDiagnosis(test_id="SC-1", category="ui_drift", root_cause="r", confidence=0.9)
    assert (d.signal, d.grounded, d.model_category, d.evidence) == ("other", True, None, ())
    assert d.healable and d.heal_blocked is None
    assert not d.model_copy(update={"heal_blocked": "no element with role 'alert'"}).healable


# ---- what the writer says about a locator (automation_write v17 / hosted v14) -------------


def test_locator_fields_are_kept_as_data_and_not_rendered() -> None:
    hosted = HostedLocatorSpec.model_validate(
        {
            "target": {"strategy": "role", "role": "button", "value": "Login"},
            "confidence": "high",
            "validated": True,
            "reason": "unique button with an accessible name",
        }
    )
    spec = hosted.to_spec()
    assert (spec.confidence, spec.validated) == ("high", True)
    assert spec.reason == "unique button with an accessible name"
    plain = LocatorSpec.model_validate({"target": {"role": "button", "name": "Login"}})
    assert render_locator(spec) == render_locator(plain)  # never in the TypeScript
    assert (plain.confidence, plain.validated, plain.reason) == (None, None, "")


def test_a_locator_confidence_is_high_medium_or_low() -> None:
    with pytest.raises(ValidationError):
        LocatorSpec.model_validate({"target": {"text": "Login"}, "confidence": "sure"})


def _click_page(steps: list[dict[str, Any]], params: list[str]) -> dict[str, Any]:
    return {
        "name": "CartPage",
        "url_path": "/cart",
        "elements": [
            {"name": n, "locator": {"target": {"role": r, "name": n}}}
            for n, r in (("addToCart", "button"), ("quantity", "textbox"))
        ],
        "actions": [{"name": "add", "params": params, "steps": steps}],
    }


def test_a_click_with_a_value_does_not_refuse_the_page() -> None:
    """SHOP-15, 2026-12-23, gpt-oss."""
    click = {"op": "click", "element": "addToCart", "arg": "productName"}
    fill = {"op": "fill", "element": "quantity", "arg": "count"}
    (alone,) = OllamaPageModel.model_validate(_click_page([click], ["productName"])).actions
    assert (alone.params, alone.steps[0].arg) == ((), None)
    (both,) = OllamaPageModel.model_validate(
        _click_page([fill, click], ["count", "productName"])
    ).actions
    assert both.params == ("count",) and both.steps[0].arg == "count"


def test_a_fill_without_its_value_is_still_refused() -> None:
    steps = [
        {"op": "fill", "element": "quantity"},
        {"op": "click", "element": "addToCart", "arg": "count"},
    ]
    with pytest.raises(ValidationError):
        OllamaPageModel.model_validate(_click_page(steps, ["count"]))


def test_what_the_writer_says_about_a_locator_is_moved_into_it() -> None:
    """SHOP-15, 2026-12-24, gpt-oss: next to the locator, in every element."""
    page = _click_page([{"op": "click", "element": "addToCart"}], [])
    said = {"confidence": "high", "validated": True, "reason": "role and name"}
    page["elements"][0] |= said
    page["elements"][1]["locator"] |= {"confidence": "low"}
    page["elements"][1] |= said
    first, second = (e.locator for e in OllamaPageModel.model_validate(page).elements)
    assert (first.confidence, first.validated, first.reason) == ("high", True, "role and name")
    assert (second.confidence, second.reason) == ("low", "role and name")  # its own wins
    with pytest.raises(ValidationError, match="colour"):  # anything else is still refused
        page["elements"][0]["colour"] = "red"
        OllamaPageModel.model_validate(page)


@pytest.mark.parametrize(
    ("call", "fixed"),
    [
        ("addToCart('Baseball Cap')", "addToCart()"),
        ("addToCart('Coffee Mug')", "addToCart('Coffee Mug')"),  # it clicks another product
        ("addToCart(product)", "addToCart(product)"),  # unknown value
        ("addToCart()", "addToCart()"),
    ],
)
def test_a_value_the_clicked_button_names_anyway_is_left_out(call: str, fixed: str) -> None:
    """SHOP-15, 2026-12-24, gpt-oss: the plan's addToCart(productName), a click on one button."""
    button = {"target": {"role": "button", "name": "Add Baseball Cap to cart"}}
    step = {"element": "addCap", "op": "click", "arg": "productName"}
    page = {
        "name": "ProductsPage",
        "url_path": "/inventory",
        "elements": [{"name": "addCap", "meaning": "adds it", "locator": button}],
        "actions": [{"name": "addToCart", "params": ["productName"], "steps": [step]}],
    }
    for steps in ([step], [{k: v for k, v in step.items() if k != "arg"}]):
        page["actions"] = [{"name": "addToCart", "params": ["productName"], "steps": steps}]
        script = {"scenario_id": "SC-1", "code": f"await productsPage.{call};"}
        draft = OllamaAutomationDraft.model_validate({"pages": [page], "scripts": [script]})
        assert draft.scripts[0].code == f"await productsPage.{fixed};"
