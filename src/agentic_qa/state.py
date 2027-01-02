"""Typed artifacts passed between agents, and the workflow state that carries them."""

import json
import operator
import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

FailureCategory = Literal[
    "product_bug", "locator_issue", "ui_drift", "test_data", "environment", "timing", "script_logic"
]
HEALABLE: frozenset[str] = frozenset({"locator_issue", "ui_drift"})  # requirements.md §3 guard


class Artifact(BaseModel):
    # frozen: an agent can't mutate another agent's output; extra="forbid": a misspelled
    # field from a model's structured output fails instead of vanishing.
    model_config = ConfigDict(frozen=True, extra="forbid")


class AcceptanceCriterion(Artifact):
    id: str = Field(pattern=r"^AC-\d+$")
    text: str = Field(min_length=1)


class Question(Artifact):
    text: str = Field(min_length=1, max_length=300)
    blocking: bool  # True: no correct test can be written without the answer


class RequirementDraft(Artifact):
    """What the MODEL returns. No ids, no story_id: code adds those (agents.requirement)."""

    title: str = Field(min_length=1, max_length=120)
    actors: tuple[str, ...] = Field(min_length=1)
    preconditions: tuple[str, ...] = ()
    acceptance_criteria: tuple[str, ...] = Field(min_length=1, max_length=12)
    questions: tuple[Question, ...] = ()
    out_of_scope: tuple[str, ...] = ()


class RequirementSpec(Artifact):
    story_id: str
    title: str
    actors: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    acceptance_criteria: tuple[AcceptanceCriterion, ...] = Field(min_length=1)
    # of the story, but not asked for in "What to cover" (WorkflowState.focus): not tested
    not_covered: tuple[AcceptanceCriterion, ...] = ()
    questions: tuple[Question, ...] = ()
    out_of_scope: tuple[str, ...] = ()

    @property
    def blocking_questions(self) -> tuple[Question, ...]:
        return tuple(q for q in self.questions if q.blocking)


ScenarioKind = Literal["positive", "negative", "boundary", "accessibility", "security"]
CriterionId = Annotated[str, StringConstraints(pattern=r"^AC-\d+$")]
# One line of a scenario: stripped, never empty, bounded (it ends up in prompts and code).
Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class ScenarioDraft(Artifact):
    """What the MODEL returns for one scenario. No SC id: code assigns it (agents.test_design)."""

    title: str = Field(min_length=1, max_length=120)
    kind: ScenarioKind
    # Among the scenarios of this plan, 1 = most important. Code sorts by it and numbers the
    # plan 1, 2, 3 … (agents.test_design)
    relative_priority: int = Field(ge=1)
    criterion_ids: tuple[CriterionId, ...] = Field(min_length=1)
    preconditions: tuple[Line, ...] = ()
    steps: tuple[Line, ...] = Field(min_length=1, max_length=12)
    expected: tuple[Line, ...] = Field(min_length=1, max_length=6)
    test_data: tuple[Line, ...] = ()


DEFAULT_PLAN_SCENARIOS = 4  # most test cases of a plan when no limit is set
MAX_PLAN_SCENARIOS = 20  # one plan, whatever the limit


class TestDesignDraft(Artifact):
    """What the MODEL returns: the scenarios of one plan."""

    __test__ = False  # pytest: this is not a test class
    scenarios: tuple[ScenarioDraft, ...] = Field(min_length=1, max_length=MAX_PLAN_SCENARIOS)


class Scenario(Artifact):
    id: str = Field(pattern=r"^SC-\d+$")
    title: str
    kind: ScenarioKind
    # 1 = most important, unique in the plan. None: a plan saved before 2026-12-24
    relative_priority: int | None = Field(default=None, ge=1)
    criterion_ids: tuple[str, ...] = Field(min_length=1)  # traceability: scenario → AC
    preconditions: tuple[str, ...] = ()
    steps: tuple[str, ...] = Field(min_length=1)
    expected: tuple[str, ...] = Field(min_length=1)
    test_data: tuple[str, ...] = ()


class TestPlan(Artifact):
    __test__ = False  # pytest: this is not a test class
    story_id: str
    scenarios: tuple[Scenario, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _priorities_are_unique(self) -> Self:
        ranks = (s.relative_priority for s in self.scenarios)
        given = [r for r in ranks if r is not None]
        if len(given) != len(set(given)):
            raise ValueError("two scenarios of a plan have the same relative_priority")
        return self

    def coverage(self) -> dict[str, tuple[str, ...]]:
        """AC id -> ids of the scenarios that check it (the traceability matrix)."""
        out: dict[str, list[str]] = {}
        for s in self.scenarios:
            for c in s.criterion_ids:
                out.setdefault(c, []).append(s.id)
        return {k: tuple(v) for k, v in out.items()}


ScenarioId = Annotated[str, StringConstraints(pattern=r"^SC-\d+$")]


class AutomationTestCase(Artifact):
    """One planned scenario, walked through in the real app by the exploration subgraph
    (agents/orchestrator_worker.py): steps exact enough to automate. The plan's scenario stays
    what is tested; this says how."""

    scenario_id: ScenarioId
    title: str
    # copied from the scenario by code: its place among the plan's scenarios, 1 = most important
    relative_priority: int | None = Field(default=None, ge=1)
    description: str
    steps: tuple[str, ...] = Field(min_length=1)  # one browser action or check each
    # found by code (automation/page_path.py): steps that use a page the test is not on
    step_problems: tuple[str, ...] = ()
    # exploring ended early: what of the scenario the browser never got to. Not in `steps`,
    # nobody saw how the app does it
    not_reached: tuple[str, ...] = ()
    # "Verify ..." steps that match nothing exploring captured: the reviewer looks at them
    unproven_checks: tuple[str, ...] = ()
    # what exploring did in the app on the way and the steps don't say (automation/left_out.py)
    left_out: tuple[str, ...] = ()

    def numbered_steps(self) -> str:
        return "\n".join(f"{i}. {step}" for i, step in enumerate(self.steps, start=1))


class ScriptDraft(Artifact):
    """What the MODEL writes for one scenario. No path: code names the file (agents.automation)."""

    scenario_id: ScenarioId
    code: str = Field(min_length=1, max_length=8000)


# ---- Page Object Model (Step 6 revision, D47-D53) ----------------------------------------
# The model describes page objects as DATA; agentic_qa.automation.pages renders the
# TypeScript. A locator is therefore never code the model wrote (D48), and the healer
# (Step 9) finds and replaces one element's LocatorSpec instead of editing TypeScript.

# The 7 recommended Playwright locators, in the docs' preference order. No css/xpath (D52).
LocatorStrategy = Literal["role", "text", "label", "placeholder", "alt_text", "title", "test_id"]
AriaRole = Literal[
    "alert", "alertdialog", "article", "banner", "button", "cell", "checkbox", "columnheader",
    "combobox", "complementary", "contentinfo", "dialog", "form", "grid", "gridcell", "group",
    "heading", "img", "link", "list", "listbox", "listitem", "main", "menu", "menubar",
    "menuitem", "menuitemcheckbox", "menuitemradio", "navigation", "option", "paragraph",
    "progressbar", "radio", "radiogroup", "region", "row", "rowgroup", "rowheader", "search",
    "searchbox", "separator", "slider", "spinbutton", "status", "switch", "tab", "table",
    "tablist", "tabpanel", "textbox", "toolbar", "tooltip", "tree", "treeitem",
]  # fmt: skip
# Text that ends up inside a TS string literal: no control characters (newlines, tabs);
# code escapes \ and ' when rendering (automation.pages.ts_string).
LocatorText = Annotated[
    str, StringConstraints(min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
]
# A TypeScript member name: cartBadge, login, username
Member = Annotated[str, StringConstraints(pattern=r"^[a-z][A-Za-z0-9]{0,39}$")]
# How sure the writer is of a locator (automation_write v17 / hosted v14, 2026-12-19)
LocatorConfidence = Literal["high", "medium", "low"]
RESERVED_MEMBERS = frozenset({"page", "goto", "constructor"})
# what each reserved member already is in a generated page object (said in the error)
RESERVED_WHY = {
    "page": "the Playwright page",
    "goto": "the built-in goto() that opens the page's url_path",
    "constructor": "the class constructor",
}


_STRATEGY_FIELDS: tuple[LocatorStrategy, ...] = (
    "role", "text", "label", "placeholder", "alt_text", "title", "test_id"
)  # fmt: skip
# Snapshot lines Playwright shows that are not ARIA roles getByRole can find.
NOT_A_ROLE = frozenset({"generic", "strong", "emphasis", "text", "term", "definition"})


class Locator(Artifact):
    """ONE getBy… call, written the way Playwright reads: exactly one of the strategy keys,
    plus `name` for a role. {"role": "button", "name": "Login"} -> getByRole('button',
    { name: 'Login', exact: true }); {"label": "Username"}; {"test_id": "status-text"}.
    (Not strategy + value: qwen2.5 put the role into `value`, 2026-12-08.)"""

    role: AriaRole | None = None
    name: LocatorText | None = None  # accessible name, only with role (may be omitted)
    text: LocatorText | None = None
    label: LocatorText | None = None
    placeholder: LocatorText | None = None
    alt_text: LocatorText | None = None
    title: LocatorText | None = None
    test_id: LocatorText | None = None
    exact: bool = True  # ignored for test_id (getByTestId has no exact option)

    @model_validator(mode="after")
    def _one_strategy(self) -> "Locator":
        given = [f for f in _STRATEGY_FIELDS if getattr(self, f) is not None]
        if len(given) != 1:
            raise ValueError(
                f"give exactly one of {', '.join(_STRATEGY_FIELDS)} (got {given or 'none'})"
            )
        if self.name is not None and self.role is None:
            raise ValueError("name goes with role only")
        return self

    @property
    def strategy(self) -> LocatorStrategy:
        return next(f for f in _STRATEGY_FIELDS if getattr(self, f) is not None)

    @property
    def value(self) -> str | None:
        """The string a user sees (role: its name, may be None); test id for test_id."""
        if self.strategy == "role":
            return self.name
        return cast(str, getattr(self, self.strategy))


class LocatorSpec(Artifact):
    """A locator as data, at most one level of scoping (flat, not recursive: local models'
    JSON-schema grammars handle it). Rendered in this order:
        within[.filter({ hasText: within_has_text })][.filter({ has: within_has })]
        .target[.filter({ hasText: has_text })]
    e.g. getByRole('article').filter({ has: getByRole('heading', { name: 'Item A',
    exact: true }) }).getByRole('button', { name: 'Edit', exact: true })"""

    target: Locator
    within: Locator | None = None  # the container, e.g. role article
    within_has_text: LocatorText | None = None
    within_has: Locator | None = None
    has_text: LocatorText | None = None
    # What the writer says about the locator (v17 / hosted v14): kept in the page objects'
    # JSON, never rendered into TypeScript. `validated`: it checked the locator in the live
    # browser. Optional: older prompts and Step 9's candidates don't give them.
    confidence: LocatorConfidence | None = None
    validated: bool | None = None
    reason: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def _filters_need_a_container(self) -> "LocatorSpec":
        if self.within is None and (self.within_has_text or self.within_has):
            raise ValueError("within_has_text / within_has need a within container")
        return self


class PageElement(Artifact):
    name: Member  # becomes `readonly <name>: Locator`
    locator: LocatorSpec
    # "cart counter in the header": intent for Step 9. Optional: qwen2.5 left it out even
    # when required (Ollama's grammar doesn't enforce required fields, 2026-12-08).
    meaning: str = Field(default="", max_length=120)


class ActionStep(Artifact):
    element: Member  # an element of the same page
    op: Literal["click", "fill", "check", "uncheck", "select_option", "press"]
    # A parameter of the action; required for fill/press/select_option without option.
    arg: Member | None = None
    # select_option only, instead of arg (D96): a fixed option, the label exactly as the
    # snapshot lists it (`- option "..."`); pages.page_problems checks it is there.
    # SHOP-20 (2026-12-11): Claude built a fixed sort option into an action on every try.
    option: str | None = Field(
        default=None, min_length=1, max_length=120, pattern=r"^[^\x00-\x1f\x7f]+$"
    )


class PageAction(Artifact):
    name: Member  # login
    params: tuple[Member, ...] = Field(default=(), max_length=6)  # ("username", "password")
    steps: tuple[ActionStep, ...] = Field(min_length=1, max_length=10)


# role -> what a renamed element's name ends with (PageModel._rename_elements_named_like_actions)
_ROLE_SUFFIX = {
    "button": "Button",
    "link": "Link",
    "textbox": "Field",
    "searchbox": "Field",
    "combobox": "Select",
    "checkbox": "Checkbox",
    "radio": "Radio",
    "heading": "Heading",
}
_MEMBER = re.compile(r"[a-z][A-Za-z0-9]{0,39}")


def _role_of(element: dict[str, Any]) -> str | None:
    locator = element.get("locator")
    target = locator.get("target") if isinstance(locator, dict) else None
    role = target.get("role") if isinstance(target, dict) else None
    return role if isinstance(role, str) else None


def _member_for(name: str, role: str | None, taken: set[str]) -> str | None:
    """finish + button -> finishButton; a free, valid member name, or None (then the clash
    is left for _consistent to report)."""
    suffixes = [_ROLE_SUFFIX[role]] if role in _ROLE_SUFFIX else []
    suffixes = [s for s in suffixes if not name.lower().endswith(s.lower())] + ["Element"]
    for suffix in suffixes:
        candidate = name + suffix
        if candidate not in taken and _MEMBER.fullmatch(candidate):
            return candidate
    return None


def _param_fix(page: str, action: "PageAction", arg: str) -> str:
    """How to fix an arg that is not a parameter: the action with it as a parameter, and the
    call a spec makes (SHOP-20). Built from the draft's own names."""
    params = [*action.params, *([arg] if arg not in action.params else [])]
    fixture = page[0].lower() + page[1:]
    selects = any(s.op == "select_option" for s in action.steps)
    value = "'<option label>'" if selects else "'<text>'"
    call_args = ", ".join(value if p == arg else p for p in params)
    return (
        f"Add {arg!r} to params, for example {action.name}({', '.join(params)}), and call "
        f"{fixture}.{action.name}({call_args}) in the spec, with the value the scenario needs"
    )


def _check_page(
    page: str, elements: Sequence[str], actions: Sequence["PageAction"], *, clash_hint: bool
) -> None:
    """Names unique and not reserved; every action step valid. clash_hint (Ollama only,
    ollama-fixes 1.19): say how to fix an element/action name clash."""
    action_names = [a.name for a in actions]
    names = [*elements, *action_names]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        message = f"{page}: names used twice: {', '.join(dupes)}"
        if clash_hint and any(d in elements and d in action_names for d in dupes):
            message += (
                "; an element and an action can't share a name: name the element after "
                "what it is (finishButton) and the action after what it does (finish)"
            )
        raise ValueError(message)
    if reserved := sorted(set(names) & RESERVED_MEMBERS):
        # SHOP-17 (2026-12-10, Claude): an action named goto on both attempts; the bare
        # "reserved names: goto" did not say why or what to use instead
        why = "; ".join(f"{n} is {RESERVED_WHY[n]}" for n in reserved)
        raise ValueError(
            f"{page}: reserved names: {', '.join(reserved)} ({why}); every page object "
            "already has these. Rename the element or action after what it does or where it "
            "leads, for example openDetails"
        )
    for action in actions:
        where = f"{page}.{action.name}"
        if len(set(action.params)) != len(action.params):
            raise ValueError(f"{where}: a parameter is listed twice")
        used: set[str] = set()
        for step in action.steps:
            if step.element not in elements:
                raise ValueError(f"{where}: unknown element {step.element!r}")
            selects = step.op == "select_option"
            if step.option is not None and not selects:
                raise ValueError(
                    f"{where}: {step.op} takes no option; only select_option picks a fixed option"
                )
            if selects and step.option is not None and step.arg is not None:
                raise ValueError(f"{where}: select_option takes an arg or an option, not both")
            needs_arg = step.op in ("fill", "press") or (selects and step.option is None)
            if needs_arg and step.arg is None:
                either = (
                    "an option, the label exactly as the snapshot lists it, or an arg, the name "
                    "of one of the action's params"
                    if selects
                    else "an arg, the name of one of the action's params"
                )
                raise ValueError(
                    f"{where}: {step.op} needs {either}. {_param_fix(page, action, 'value')}"
                )
            if not needs_arg and step.arg is not None and not selects:
                raise ValueError(f"{where}: {step.op} takes no arg")
            if step.arg is not None:
                if step.arg not in action.params:
                    # SHOP-20 (2026-12-11): an action meant to pick a fixed option used an arg
                    # it never listed in params, on both attempts; the bare "is not a
                    # parameter" said what was wrong but not how to fix it
                    fixed = (
                        " To pick a fixed option instead, replace arg with option and the "
                        "label exactly as the snapshot lists it."
                        if selects
                        else ""
                    )
                    raise ValueError(
                        f"{where}: {step.arg!r} is not a parameter. An arg must be one of the "
                        f"action's params, and the spec passes the value.{fixed} "
                        f"{_param_fix(page, action, step.arg)}"
                    )
                used.add(step.arg)
        if unused := [p for p in action.params if p not in used]:
            raise ValueError(f"{where}: unused parameters: {', '.join(unused)}")


class PageModel(Artifact):
    """One page object, as data. No assertions anywhere (D50): a page object only finds
    elements and acts on them; specs check results."""

    name: str = Field(pattern=r"^[A-Z][A-Za-z0-9]{0,39}Page$")  # LoginPage
    url_path: str = Field(pattern=r"^/[A-Za-z0-9/_-]*$")  # goto(): relative, no query
    elements: tuple[PageElement, ...] = Field(min_length=1, max_length=30)
    actions: tuple[PageAction, ...] = Field(default=(), max_length=10)

    @model_validator(mode="after")
    def _consistent(self) -> "PageModel":
        _check_page(self.name, [e.name for e in self.elements], self.actions, clash_hint=False)
        return self

    @property
    def fixture(self) -> str:
        """The fixture a spec asks for: LoginPage -> loginPage."""
        return self.name[0].lower() + self.name[1:]

    @property
    def path(self) -> str:
        """LoginPage -> pages/login.page.ts; TaskDetailsPage -> pages/task-details.page.ts"""
        stem = re.sub(r"(?<!^)(?=[A-Z])", "-", self.name.removesuffix("Page")).lower()
        return f"pages/{stem}.page.ts"


class ExpectationMismatch(Artifact):
    """The writer saw a page contradict a value the plan expects (SHOP-20, 2026-12-17: the
    story said $5.99, the app showed $9.99). The test still asserts the plan's
    value; this is shown at "Review the tests" and keeps the failure a product bug."""

    scenario_id: ScenarioId
    expected: str = Field(min_length=1, max_length=300)
    observed: str = Field(min_length=1, max_length=300)


class DroppedTest(Artifact):
    """A planned test that is not there, shown at "Review the tests": it could not be explored
    (at least `min_explored_test_cases` were, D123) or could not be written (at least
    `min_gated_fraction` of the explored ones were, D122)."""

    scenario_id: ScenarioId
    stage: Literal["explore", "write"] = "write"
    title: str = ""
    reason: str = Field(default="", max_length=300)


class MismatchBug(Artifact):
    """A bug the reviewer wrote at "Review the tests" for the ExpectationMismatches of one
    cause (2026-12-18): their own words, edited in the dialog and approved there. Filed in
    Jira before the tests run; those scenarios' failures are then not drafted again. One bug
    for one cause, however many scenarios show it."""

    scenario_ids: tuple[ScenarioId, ...] = Field(min_length=1, max_length=20)
    summary: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=4000)


class AutomationDraft(Artifact):
    """The page objects (data) and one spec per scenario (code), as the workflow keeps them.
    A model answers in OllamaAutomationDraft or HostedAutomationDraft; `to_draft()` gives this.
    """

    pages: tuple[PageModel, ...] = Field(min_length=1, max_length=10)
    scripts: tuple[ScriptDraft, ...] = Field(min_length=1, max_length=20)
    mismatches: tuple[ExpectationMismatch, ...] = Field(default=(), max_length=20)

    def to_draft(self) -> "AutomationDraft":
        return self


# ---- what an OLLAMA model answers: today's format + repairs (ollama-fixes 1.13, 1.15, 1.19).
# Never used for a hosted model. to_draft() turns it into the plain models above.


class OllamaLocator(Locator):
    @model_validator(mode="before")
    @classmethod
    def _snapshot_line_to_text(cls, data: Any) -> Any:
        """{"role": "generic", "name": "Sort by"} -> {"text": "Sort by"}. A snapshot line
        like `generic "Sort by"` is not a role; its name is the text a user sees. The prompt
        rule (automation_write.v3) and the retry message did not stop the model (KAN-27,
        2026-12-09: both attempts failed), so the mistake is repaired here. Without a name
        there is nothing to find: left as is, the role check rejects it."""
        if not isinstance(data, dict) or data.get("role") not in NOT_A_ROLE:
            return data
        name = data.get("name")
        others = [f for f in _STRATEGY_FIELDS if f != "role" and data.get(f) is not None]
        if not isinstance(name, str) or not name.strip() or others:
            return data
        repaired = {k: v for k, v in data.items() if k not in ("role", "name")}
        return {**repaired, "text": name}


class OllamaLocatorSpec(LocatorSpec):
    target: OllamaLocator
    within: OllamaLocator | None = None
    within_has: OllamaLocator | None = None


class OllamaPageElement(PageElement):
    locator: OllamaLocatorSpec

    @model_validator(mode="before")
    @classmethod
    def _notes_belong_to_the_locator(cls, data: Any) -> Any:
        """confidence, validated and reason next to `locator` instead of in it: move them (54
        errors in one answer, SHOP-15, 2026-12-24, gpt-oss). What the locator has itself stays."""
        if not isinstance(data, dict) or not isinstance(data.get("locator"), dict):
            return data
        notes = {k: data[k] for k in ("confidence", "validated", "reason") if k in data}
        rest = {k: v for k, v in data.items() if k not in notes}
        return {**rest, "locator": {**notes, **data["locator"]}}


def _without_click_args(action: Any) -> Any:
    steps = action.get("steps") if isinstance(action, dict) else None
    if not isinstance(steps, list | tuple) or not all(isinstance(s, dict) for s in steps):
        return action
    kept = [
        {**s, "arg": None} if s.get("op") in ("click", "check", "uncheck") else s for s in steps
    ]
    if any(s.get("op") == "fill" and s.get("arg") is None for s in kept):
        return {**action, "steps": kept}  # the unused parameter is the one it forgot to use
    used = [s.get("arg") for s in kept]
    return {**action, "steps": kept, "params": [p for p in action.get("params") or () if p in used]}


class OllamaPageModel(PageModel):
    elements: tuple[OllamaPageElement, ...] = Field(min_length=1, max_length=30)

    @model_validator(mode="before")
    @classmethod
    def _drop_empty_actions(cls, data: Any) -> Any:
        """An action with "steps": [] does nothing: drop it instead of failing the draft
        (KAN-27, 2026-12-09: the model wrote one on both attempts). If a spec still calls it,
        the gate's typecheck names the missing method and the retry passes that on."""
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list | tuple):
            return data
        kept = [
            a for a in data["actions"] if not (isinstance(a, dict) and a.get("steps") in ([], ()))
        ]
        return {**data, "actions": kept}

    @model_validator(mode="before")
    @classmethod
    def _drop_args_of_clicks(cls, data: Any) -> Any:
        """{"op": "click", "arg": "productName"} -> {"op": "click"}: a click passes no value on.
        A parameter no step uses goes too (SHOP-15, 2026-12-23, gpt-oss). If a spec still
        passes it, the gate's typecheck says so."""
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list | tuple):
            return data
        return {**data, "actions": [_without_click_args(a) for a in data["actions"]]}

    @model_validator(mode="before")
    @classmethod
    def _rename_elements_named_like_actions(cls, data: Any) -> Any:
        """Element `finish` + action `finish` (which clicks it) -> element `finishButton`.
        Both become members of one TS class, so the names must differ. SHOP-17, 2026-12-09:
        qwen2.5 sent the same clash on both attempts, though the retry named it. The action
        keeps its name (specs call it); its steps follow the renamed element. Only a clean
        element/action clash is repaired: two elements or two actions with one name still fail.
        """
        if not isinstance(data, dict):
            return data
        elements, actions = data.get("elements"), data.get("actions")
        if not isinstance(elements, list | tuple) or not isinstance(actions, list | tuple):
            return data
        if not all(isinstance(x, dict) for x in [*elements, *actions]):
            return data
        element_names = [e.get("name") for e in elements]
        action_names = [a.get("name") for a in actions]
        taken = set(element_names) | set(action_names)
        renames: dict[str, str] = {}
        for element in elements:
            old = element.get("name")
            if not isinstance(old, str) or old not in action_names:
                continue
            if element_names.count(old) > 1 or action_names.count(old) > 1:
                continue
            new = _member_for(old, _role_of(element), taken)
            if new is not None:
                renames[old] = new
                taken.add(new)
        if not renames:
            return data
        new_elements = [
            {**e, "name": renames[e["name"]]} if e.get("name") in renames else e for e in elements
        ]
        new_actions = [
            {
                **a,
                "steps": [
                    {**s, "element": renames[s["element"]]}
                    if isinstance(s, dict) and s.get("element") in renames
                    else s
                    for s in a["steps"]
                ],
            }
            if isinstance(a.get("steps"), list | tuple)
            else a
            for a in actions
        ]
        return {**data, "elements": new_elements, "actions": new_actions}

    @model_validator(mode="after")
    def _consistent(self) -> "OllamaPageModel":
        _check_page(self.name, [e.name for e in self.elements], self.actions, clash_hint=True)
        return self


_CALL_ARG = re.compile(r"""\s*(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"|[\w.]+)\s*(?:,|$)""")


def _drop_call_args(code: str, page: dict[str, Any], action: dict[str, Any]) -> str:
    """The calls of an action whose params `_without_click_args` leaves out: without those
    values too (tsc: "Expected 0 arguments, but got 1", SHOP-15, 2026-12-24, gpt-oss). Only a
    value the clicked elements name anyway: edit('Item A') that clicks "Edit
    Item A". Any other value would silently be ignored, so the check must refuse it."""
    params = list(action.get("params") or ())
    kept = list(_without_click_args(action).get("params") or ())
    gone = {i for i, p in enumerate(params) if p not in kept}
    if not gone:
        return code
    clicked = {s.get("element") for s in action["steps"] if s.get("op") == "click"}
    shown = " ".join(
        json.dumps(e.get("locator"), ensure_ascii=False)
        for e in page["elements"]
        if e.get("name") in clicked
    )

    def fewer(call: re.Match[str]) -> str:
        found = list(_CALL_ARG.finditer(call[2]))
        if "".join(m[0] for m in found) != call[2] or len(found) != len(params):
            return call[0]  # not simple values, or not one per param
        for i in gone:
            value = found[i][1] or found[i][2]
            if not value or value not in shown:
                return call[0]
        left = [m[0].strip().rstrip(",").strip() for i, m in enumerate(found) if i not in gone]
        return f"{call[1]}({', '.join(left)})"

    name = page["name"]
    target = re.escape(f"{name[:1].lower()}{name[1:]}.{action['name']}")
    return re.sub(rf"(\b{target})\(([^()]*)\)", fewer, code)


def _calls_fit(data: Any) -> Any:
    """The specs' calls without the arguments that OllamaPageModel drops from the actions."""
    try:
        scripts = []
        for script in data["scripts"]:
            code = script["code"]
            for page in data["pages"]:
                for action in page.get("actions") or ():
                    code = _drop_call_args(code, page, action)
            scripts.append({**script, "code": code})
    except (AttributeError, KeyError, TypeError):  # not the right shape: reported as such
        return data
    return {**data, "scripts": scripts}


class OllamaAutomationDraft(AutomationDraft):
    # the tool name the model sees and answers with stays AutomationDraft
    model_config = ConfigDict(title="AutomationDraft")

    pages: tuple[OllamaPageModel, ...] = Field(min_length=1, max_length=10)

    @model_validator(mode="before")
    @classmethod
    def _calls_fit_the_actions(cls, data: Any) -> Any:
        return _calls_fit(data)

    def to_draft(self) -> AutomationDraft:
        return AutomationDraft.model_validate(self.model_dump())


# ---- what a HOSTED model answers (Anthropic, OpenAI): the original format, before
# ollama-fixes 1.6 / 1.7. A locator is strategy + value (+ role), and `meaning` is required.
# No repairs: a mistake fails the schema. to_draft() converts it to the models above.


class HostedLocator(Artifact):
    """{"strategy": "role", "role": "button", "value": "Login"} -> getByRole('button',
    { name: 'Login' }); {"strategy": "label", "value": "Username"}."""

    strategy: LocatorStrategy
    # the name (role; may be left out, e.g. a container), text, label, placeholder, alt
    # text, title or test id
    value: LocatorText | None = None
    role: AriaRole | None = None  # with strategy role only
    exact: bool = True

    @model_validator(mode="after")
    def _role_iff_role_strategy(self) -> "HostedLocator":
        if (self.role is not None) != (self.strategy == "role"):
            raise ValueError("role is required with strategy role, and only there")
        if self.value is None and self.strategy != "role":
            raise ValueError(f"strategy {self.strategy} needs a value")
        return self

    def to_locator(self) -> Locator:
        if self.strategy == "role":
            return Locator(role=self.role, name=self.value, exact=self.exact)
        return Locator.model_validate({self.strategy: self.value, "exact": self.exact})


class HostedLocatorSpec(Artifact):
    target: HostedLocator
    within: HostedLocator | None = None
    within_has_text: LocatorText | None = None
    within_has: HostedLocator | None = None
    has_text: LocatorText | None = None
    confidence: LocatorConfidence | None = None
    validated: bool | None = None
    reason: str = Field(default="", max_length=200)

    def to_spec(self) -> LocatorSpec:
        return LocatorSpec(
            target=self.target.to_locator(),
            within=self.within.to_locator() if self.within else None,
            within_has_text=self.within_has_text,
            within_has=self.within_has.to_locator() if self.within_has else None,
            has_text=self.has_text,
            confidence=self.confidence,
            validated=self.validated,
            reason=self.reason,
        )


class HostedPageElement(Artifact):
    name: Member
    locator: HostedLocatorSpec
    meaning: str = Field(min_length=1, max_length=120)  # required for hosted models


class HostedPageModel(Artifact):
    name: str = Field(pattern=r"^[A-Z][A-Za-z0-9]{0,39}Page$")
    url_path: str = Field(pattern=r"^/[A-Za-z0-9/_-]*$")
    elements: tuple[HostedPageElement, ...] = Field(min_length=1, max_length=30)
    actions: tuple[PageAction, ...] = Field(default=(), max_length=10)

    @model_validator(mode="after")
    def _consistent(self) -> "HostedPageModel":
        _check_page(self.name, [e.name for e in self.elements], self.actions, clash_hint=False)
        return self

    def to_page(self) -> PageModel:
        return PageModel(
            name=self.name,
            url_path=self.url_path,
            elements=tuple(
                PageElement(name=e.name, locator=e.locator.to_spec(), meaning=e.meaning)
                for e in self.elements
            ),
            actions=self.actions,
        )


class HostedAutomationDraft(Artifact):
    model_config = ConfigDict(title="AutomationDraft")  # same tool name for every model

    pages: tuple[HostedPageModel, ...] = Field(min_length=1, max_length=10)
    scripts: tuple[ScriptDraft, ...] = Field(min_length=1, max_length=20)
    mismatches: tuple[ExpectationMismatch, ...] = Field(default=(), max_length=20)

    def to_draft(self) -> AutomationDraft:
        return AutomationDraft(
            pages=tuple(p.to_page() for p in self.pages),
            scripts=self.scripts,
            mismatches=self.mismatches,
        )


class ScriptRepair(Artifact):
    """A repair round's answer: only the specs the gate rejected, each one whole. The specs
    that passed are not sent again, so a repair can't break them (SHOP-11, 2026-12-17). `pages`
    (in the subclasses): page objects to add or change. Without them a spec that needed a page
    object nobody wrote could not be repaired at all (SHOP-15, 2026-12-25)."""

    model_config = ConfigDict(title="ScriptRepair")  # the same name for every model

    scripts: tuple[ScriptDraft, ...] = Field(min_length=1, max_length=20)

    def page_models(self) -> tuple[PageModel, ...]:
        return ()


def _without_broken_actions(page: Any) -> Any:
    """gpt-oss:20b sent a good LoginPage and, unasked, two known pages again with an action on
    an element 'page' (2026-12-25). A spec that calls a dropped action fails in the gate, which
    names it; the rest of the answer is kept."""
    try:
        names = {e["name"] for e in page["elements"]}
        kept = [a for a in page["actions"] if all(s["element"] in names for s in a["steps"])]
    except (KeyError, TypeError):  # not the right shape: reported as such
        return page
    return {**page, "actions": kept}


class OllamaScriptRepair(ScriptRepair):
    model_config = ConfigDict(title="ScriptRepair")

    pages: tuple[OllamaPageModel, ...] = Field(default=(), max_length=10)

    @model_validator(mode="before")
    @classmethod
    def _calls_fit_the_actions(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("pages"), list | tuple):
            data = {**data, "pages": [_without_broken_actions(p) for p in data["pages"]]}
        return _calls_fit(data)

    def page_models(self) -> tuple[PageModel, ...]:
        return tuple(PageModel.model_validate(p.model_dump()) for p in self.pages)


class HostedScriptRepair(ScriptRepair):
    model_config = ConfigDict(title="ScriptRepair")

    pages: tuple[HostedPageModel, ...] = Field(default=(), max_length=10)

    def page_models(self) -> tuple[PageModel, ...]:
        return tuple(p.to_page() for p in self.pages)


class ToolCall(Artifact):
    """One browser tool call made while exploring (rule 4: every answer is traceable)."""

    name: str
    args: str  # JSON as the model sent it: the placeholder, never the password
    result_excerpt: str = Field(max_length=500)
    code: str = Field(default="", max_length=4000)  # the Playwright code it ran (D102)


class GeneratedScript(Artifact):
    path: str = Field(pattern=r"^[a-z0-9-]+\.spec\.ts$")  # a bare file name: no "/", no ".."
    scenario_ids: tuple[str, ...] = Field(min_length=1)
    code: str
    # the story's Playwright tag the gate requires (automation.tags); "" = none required
    # (specs loaded from disk for --execute, older checkpoints)
    tag: str = Field(default="", pattern=r"^(@[A-Za-z0-9_.-]{1,60})?$")


class GeneratedPage(Artifact):
    """A page object as approved: its data and the TypeScript code rendered from it."""

    path: str = Field(pattern=r"^pages/[a-z0-9-]+\.page\.ts$")  # inside the run folder only
    model: PageModel
    code: str  # rendered by agentic_qa.automation.pages, never by the model


class TestOutcome(Artifact):
    """One test of one run, from Playwright's JSON report (agentic_qa.execution.report)."""

    __test__ = False
    test_id: str  # the scenario id from the title "SC-2: …" (the title itself if none)
    title: str = ""
    status: Literal["passed", "failed", "timedOut", "skipped", "interrupted"]  # Playwright's
    duration_ms: int = Field(ge=0)
    error: str | None = None  # ANSI codes stripped, trimmed: untrusted text (page content)
    error_location: str | None = None  # "sc-2.spec.ts:8"
    # Paths RELATIVE to the run folder (sandbox/generated_tests/<run_id>/); None if absent
    trace: str | None = None
    screenshot: str | None = None
    error_context: str | None = None  # ARIA snapshot at failure: Step 8/9 evidence
    failure_url: str | None = None  # page.url() at the failure (e2e/fixtures.ts, D86)


class ExecutionResult(Artifact):
    run_number: int = Field(default=1, ge=1)  # 1 = first run, 2 = re-run after a heal
    outcomes: tuple[TestOutcome, ...]
    duration_ms: int = Field(default=0, ge=0)
    exit_code: int = 0  # Playwright: 0 all passed, 1 some failed

    @property
    def failed(self) -> tuple[TestOutcome, ...]:
        return tuple(o for o in self.outcomes if o.status in {"failed", "timedOut"})


# Step 8 (D33): a FACT about the error, computed by code (agentic_qa.analysis.facts).
Signal = Literal["element_missing", "value_mismatch", "timeout", "other"]
# Evidence: one quoted line, bounded (it is checked against the run's text, then stored).
Evidence = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class DiagnosisDraft(Artifact):
    """What the MODEL returns for one failed test. Code adds test_id, signal and the guard."""

    category: FailureCategory
    root_cause: str = Field(min_length=1, max_length=400)
    evidence: tuple[Evidence, ...] = Field(min_length=1, max_length=5)  # exact quotes (D36)
    suggested_fix: str = Field(min_length=1, max_length=400)
    confidence: float = Field(ge=0.0, le=1.0)


class FailureDiagnosis(Artifact):
    test_id: str
    category: FailureCategory
    root_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: tuple[str, ...] = ()
    suggested_fix: str = ""
    signal: Signal = "other"
    grounded: bool = True  # False: evidence still not quoted after a retry (D36)
    model_category: FailureCategory | None = None  # set when the guard overrode it (D34)
    # Set by code when the page proves a heal can't be right (analysis.guard.role_guard).
    # The category stays the model's judgement; healing is a code decision.
    heal_blocked: str | None = None
    # D99: the corrected assertion, when the snapshot at the failure proves that the page
    # shows the expected state (healing.assertions). Found by code, never by the model.
    assertion_fix: str | None = None

    @property
    def healable(self) -> bool:
        if self.assertion_fix is not None:
            return True
        return self.category in HEALABLE and self.heal_blocked is None

    def may_heal(self, min_confidence: float) -> bool:
        """D40: the router's (and the healer's) predicate. Code, never the model. An
        assertion fix is proven by the snapshot, so the model's confidence doesn't count."""
        if self.assertion_fix is not None:
            return True
        return self.healable and self.grounded and self.confidence >= min_confidence


# ---- Step 9: self-healing (self-healing.md) -----------------------------------------------


class ElementChoice(Artifact):
    """What the MODEL returns, only when code's phase A has no clear winner (D41): one of
    the refs code listed, or null for "none of them". It can't name another element."""

    ref: str | None = Field(default=None, max_length=10)
    reason: str = Field(min_length=1, max_length=300)


class HealingPatch(Artifact):
    """One verified heal: ONE page-object element gets a new LocatorSpec (§4.3). Only a
    patch whose affected specs all passed on the patched copy is ever built (§4.4)."""

    test_id: str  # the failing test that triggered the heal
    page_path: str  # pages/login.page.ts
    element: str  # "LoginPage.loginButton"
    old_spec: LocatorSpec
    new_spec: LocatorSpec
    old_locator: str  # rendered (page.…), for humans and the report
    new_locator: str
    strategy: LocatorStrategy
    probe_counts: dict[str, int]  # every candidate tried -> matches at the failure point
    affected_specs: tuple[str, ...]  # every spec using the page's fixture: all re-run
    # test id -> "passed" or "failed at <locator>" (a later drift in the same test, D54)
    rerun: dict[str, str] = {}
    diff: str  # the page object's unified diff (one constructor line)
    page_code: str  # the re-rendered page object: what apply_heal writes after approval
    model_picked: bool = False  # True: phase A needed the model to pick the element
    criterion_ids: tuple[str, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class AssertionPatch(Artifact):
    """One verified assertion repair (D99): statements of ONE spec, each proven by the page
    snapshot at its failure, and the patched copy passed the gate and the test."""

    test_id: str
    spec_path: str
    old: tuple[str, ...] = Field(min_length=1)  # the statements, in the order they failed
    new: tuple[str, ...] = Field(min_length=1)
    proof: tuple[str, ...] = Field(min_length=1)  # what the snapshot shows, one per statement
    old_code: str  # the approved spec: apply_heal refuses if it changed
    new_code: str
    diff: str
    criterion_ids: tuple[str, ...] = ()


HealStage = Literal[
    "predicate", "locate", "discover", "match", "candidates", "count", "gate", "rerun", "duplicate"
]


class HealFailure(Artifact):
    """A healable diagnosis that did NOT become a patch, and why: the human reads it, and
    Step 10 counts it (heal success rate)."""

    test_id: str
    stage: HealStage
    reason: str = Field(max_length=1000)


class QualityReport(Artifact):
    """Step 10 (D55): computed by CODE from the run's state; no LLM judge in the workflow.
    scores: 0..1 rates (higher = better); counts: raw numbers; findings: what a human must
    look at (one line each)."""

    scores: dict[str, float]
    summary: str
    counts: dict[str, int] = {}
    findings: tuple[str, ...] = ()


# ---- Step 11: MCP integrations (Jira, Git, DB). Code builds every payload; a human approves.


SourceKind = Literal["jira", "confluence", "file", "text"]


class StorySource(Artifact):
    """Where part of the story came from (the text itself is in WorkflowState.story)."""

    kind: SourceKind
    ref: str  # issue key, page id, file name, "inline"
    title: str = ""
    chars: int = Field(ge=0)  # characters kept
    truncated: bool = False
    # YYYY-MM-DD when the source says (Jira/Confluence fields, a file's timestamps); "" = unknown
    created: str = Field(default="", pattern=r"^([0-9]{4}-[0-9]{2}-[0-9]{2})?$")
    updated: str = Field(default="", pattern=r"^([0-9]{4}-[0-9]{2}-[0-9]{2})?$")


class SeedFact(Artifact):
    """What the read-only DB server (D63) says about a username a test uses."""

    username: str = Field(max_length=64)
    exists: bool
    locked: bool | None = None  # None: the user doesn't exist


class DefectDraft(Artifact):
    """A Jira Bug, built by CODE from a product_bug diagnosis (D61). Shown in full to the
    human who approves it; file_defects sends exactly these bytes."""

    test_id: str
    story_key: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9]{1,9}-\d+$")
    summary: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=4000)
    fingerprint: str = Field(pattern=r"^aqa-[0-9a-f]{8}$")  # dedup label (same failure = same)
    # every scenario this one bug covers (same cause); () = only test_id
    scenario_ids: tuple[str, ...] = ()


class FiledDefect(Artifact):
    fingerprint: str
    key: str  # KAN-41
    created: bool  # False: an issue with this fingerprint label existed already (dedup)
    linked_to: str | None = None
    # the scenarios the bug covers; a scenario listed here is never drafted again
    test_ids: tuple[str, ...] = ()


def _inside_repo(path: str) -> str:
    if ".." in path.split("/"):
        raise ValueError(f"{path!r} leaves the repo: use a path inside it, without '..'")
    return path


# a path inside the repo: relative, forward slashes, no "..", no leading "/"
RepoPath = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z0-9_.@-][A-Za-z0-9_.@/-]{0,199}$"),
    AfterValidator(_inside_repo),
]

# D93: where --commit commits. automation_repo when this run wrote approved changes to the
# clone (--automation-repo / --repo-tests), else the dedicated sandbox test repo (D62).
CommitTarget = Literal["automation_repo", "test_repo"]


class CommitFile(Artifact):
    path: RepoPath  # test_repo: inside the story folder; automation_repo: a repo path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PullRequestDraft(Artifact):
    """Server mode: the approved commit is pushed to a new branch and a pull request opened."""

    repository: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
    base: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(max_length=10_000)


PullRequestState = Literal["draft", "ready", "closed"]


class OpenedPullRequest(Artifact):
    """Server mode: the reviewed repository changes, pushed to the run's branch and opened as
    a draft pull request BEFORE "Review the repository changes", so the reviewer can read them
    on GitHub. Approving marks it ready for review; rejecting closes it. `draft` False: GitHub
    has no draft pull requests for this repository (a private one on GitHub Free), so it was
    opened as a normal one whose title starts with DRAFT_TITLE_PREFIX until it is approved."""

    url: str = Field(min_length=1, max_length=500)
    number: int = Field(ge=1)
    node_id: str = Field(default="", max_length=200)  # GraphQL id: marks a draft ready
    branch: str = Field(pattern=r"^agentic-qa/[a-z0-9-]{1,50}$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    title: str = Field(min_length=1, max_length=256)
    draft: bool
    state: PullRequestState = "draft"


DRAFT_TITLE_PREFIX = "[Draft] "


class CommitDraft(Artifact):
    """One commit, after its own approval. test_repo (D62): the approved specs + page objects
    on a new branch of sandbox/test-repo. automation_repo (D93): the files apply_repo_changes
    wrote, on the clone's branch they were written to. Never pushed."""

    target: CommitTarget = "test_repo"
    branch: str = Field(pattern=r"^agentic-qa/(?:[0-9a-f]{32}|[a-z0-9-]{1,40}-[0-9a-f]{8})$")
    message: str = Field(min_length=1, max_length=500)
    files: tuple[CommitFile, ...] = Field(min_length=1)
    pull_request: PullRequestDraft | None = None


class CommitResult(Artifact):
    target: CommitTarget = "test_repo"
    branch: str
    files: tuple[str, ...]
    detail: str = Field(max_length=500)  # the server's answer to git_commit
    url: str = ""  # the pull request, when one was opened


# ---- automation repo analysis (cloned repo -> inventory + RAG -> reviewed change plan) ------

RepoKind = Literal["framework_only", "has_tests"]
ChangeAction = Literal["reuse", "extend", "create"]
ChangeKind = Literal["page_object", "fixture", "spec", "helper"]


class RepoPageObject(Artifact):
    path: str
    name: str  # LoginPage
    base: str = ""  # BasePage, when it extends one
    members: tuple[str, ...] = ()  # public fields and methods


class RepoFixture(Artifact):
    path: str
    names: tuple[str, ...]  # fixtures declared in base.extend<{ ... }>


class RepoSpec(Artifact):
    path: str
    titles: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


class RepoProfile(Artifact):
    """What the automation repo HAS, found by code (not search): the analysis is checked
    against it, so a plan can't reuse a file or class that doesn't exist."""

    url: str
    commit: str
    kind: RepoKind
    files: tuple[str, ...] = ()  # every ingested file
    pages: tuple[RepoPageObject, ...] = ()
    fixtures: tuple[RepoFixture, ...] = ()
    specs: tuple[RepoSpec, ...] = ()
    framework_files: tuple[str, ...] = ()  # config, base page, fixtures index, README

    def symbols(self, path: str) -> set[str]:
        """Class, member, fixture and test names a file declares; for a spec also every
        describe group ("A > B > title" declares "A" and "A > B"): extending a spec means
        adding a test to one of them (found on a real repo, 2026-12-10)."""
        out: set[str] = set()
        for p in self.pages:
            if p.path == path:
                out |= {p.name, *p.members}
        for f in self.fixtures:
            if f.path == path:
                out |= set(f.names)
        for s in self.specs:
            if s.path == path:
                out |= set(s.titles)
                for title in s.titles:
                    parts = title.split(" > ")
                    out |= {" > ".join(parts[:n]) for n in range(1, len(parts))}
        return out


DETAILS_CEILING = 10_000  # chars; APP_AUTOMATION_MAX_DETAILS may not exceed it


def _ask_for_scenario_ids(schema: dict[str, Any]) -> None:
    """A model that builds its answer from the schema (Ollama) leaves out what is optional
    there: qwen2.5 linked no scenario to any spec (SHOP-15, 2026-12-21). An empty list is fine."""
    schema["required"] = [*schema["required"], "scenario_ids"]


class ChangeItem(Artifact):
    model_config = ConfigDict(json_schema_extra=_ask_for_scenario_ids)

    action: ChangeAction
    kind: ChangeKind
    path: RepoPath  # existing file for reuse / extend, proposed file for create
    symbol: str = Field(min_length=1, max_length=120)  # class, fixture or test it is about
    scenario_ids: tuple[str, ...] = Field(default=(), max_length=20)
    # Members or tests to add. The working limit is APP_AUTOMATION_MAX_DETAILS, checked by
    # code (a retry, not a schema error); this ceiling only stops a runaway answer.
    details: str = Field(default="", max_length=DETAILS_CEILING)
    reason: str = Field(min_length=1, max_length=400)
    evidence: tuple[str, ...] = Field(default=(), max_length=8)  # chunk ids it relies on

    @field_validator("evidence")
    @classmethod
    def _ids_without_brackets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """<repo> shows a chunk as "[id]", and gpt-oss copied the brackets three times in a row
        (SHOP-15, 2026-12-23). The id itself is still checked."""
        ids = (e.strip() for e in value)
        return tuple(e[1:-1].strip() if e[:1] == "[" and e[-1:] == "]" else e for e in ids)


class ChangePlanDraft(Artifact):
    """What the MODEL answers in the repo_analysis node."""

    items: tuple[ChangeItem, ...] = Field(min_length=1, max_length=40)
    conventions: str = Field(min_length=1, max_length=1500)  # base class, imports, folders


class ChangePlan(Artifact):
    """The checked plan: what a human approves before tests are generated."""

    story_id: str
    repo_url: str
    repo_commit: str
    repo_kind: RepoKind
    items: tuple[ChangeItem, ...]
    conventions: str


# ---- writing the approved changes into the clone (repo_write; committed only by --commit) --

RepoWriteAction = Literal["extend", "create"]
MAX_REPO_FILE_CHARS = 60_000
_SHA256 = r"^[0-9a-f]{64}$"


class RepoFileDraft(Artifact):
    path: RepoPath
    content: str = Field(min_length=1, max_length=MAX_REPO_FILE_CHARS)  # the WHOLE new file


class RepoChangesDraft(Artifact):
    """What the MODEL answers in the repo_write node: one complete file per extend / create
    item of the approved change plan."""

    files: tuple[RepoFileDraft, ...] = Field(min_length=1, max_length=20)
    notes: str = Field(default="", max_length=1000)  # anything the reviewer should know


class RepoFileText(Artifact):
    """What the MODEL answers when the files are written one at a time (D118): code already
    knows which file it asked for, so the answer has no path."""

    content: str = Field(min_length=1, max_length=MAX_REPO_FILE_CHARS)  # the WHOLE new file
    notes: str = Field(default="", max_length=1000)


class RepoFileChange(Artifact):
    path: RepoPath
    action: RepoWriteAction
    content: str
    sha256: str = Field(pattern=_SHA256)  # of content: checked again before writing
    base_sha256: str | None = Field(default=None, pattern=_SHA256)  # the file when drafted
    added: int = Field(ge=0)  # diff lines, for the gate and the report
    removed: int = Field(ge=0)


class RepoChanges(Artifact):
    """What a human approves: complete files + the unified diff against the pinned commit."""

    repo_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    branch: str = Field(pattern=r"^agentic-qa/[a-z0-9-]{1,40}-[0-9a-f]{8}$")
    files: tuple[RepoFileChange, ...] = Field(min_length=1)
    diff: str
    notes: str = ""


class RepoCheck(Artifact):
    """The changed repo tests, run from the new branch's files before any commit. `ran` False:
    they could not be run here (no node_modules in the clone); `detail` says why."""

    ran: bool
    outcomes: tuple[TestOutcome, ...] = ()
    detail: str = Field(default="", max_length=1500)

    @property
    def failed(self) -> bool:
        return self.ran and (
            not self.outcomes or any(o.status not in ("passed", "skipped") for o in self.outcomes)
        )


class RepoWriteResult(Artifact):
    """Written to the clone's working tree on a new local branch. Committed only by --commit
    after its own approval (D93); never pushed."""

    branch: str
    files: tuple[str, ...]


# ---- the automation repo's own tests, run in a sandbox copy (--repo-tests, D87-D89) -----


class RepoTest(Artifact):
    """One selected test of the team's repo, as `playwright test --list` showed it."""

    __test__ = False
    file: str  # relative to the repo's testDir: ui/login.spec.ts
    title: str  # describe > … > title
    tags: tuple[str, ...] = ()
    test_id: str = Field(pattern=r"^[a-z0-9-]{1,64}$")  # healing folders use it


class RepoSuite(Artifact):
    """What a human approves: the repo commit, the tests, and every copied file's sha256.
    The copy is sandbox/repo_runs/<run_id>/; execution re-checks the manifest (D30)."""

    repo_url: str
    repo_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    project: str  # the repo's Playwright project that runs (chromium)
    tests: tuple[RepoTest, ...] = Field(min_length=1)
    manifest: dict[str, str]  # copy-relative path -> sha256
    healed: tuple[str, ...] = ()  # page files an approved heal rewrote (-> the clone, D91)


# "Review the tests": how many times a reviewer may send the tests back with a comment
MAX_SCRIPT_CHANGES = 2
# "Review the failed run" (2026-12-17): how many times, apart from the above, a reviewer may
# send the tests back after a run of them failed
MAX_FAILURE_CHANGES = 2
# "Review the change plan" (2026-12-30): how many times a reviewer may have it corrected
MAX_CHANGE_PLAN_CHANGES = 2


class ApprovalDecision(Artifact):  # what a human sends to resume
    approved: bool
    reviewer: str = Field(min_length=1)
    comment: str = ""
    # approve_change_plan / approve_scripts / review_failures only: not approved, but rewritten
    # as the comment asks
    change_requested: bool = False
    # review_failures only: look for a repair, then ask again (D117)
    try_healing: bool = False
    # approve_scripts only: file these bugs now, then ask "Review the tests" again
    file_bugs: tuple[MismatchBug, ...] = Field(default=(), max_length=20)

    @model_validator(mode="after")
    def _a_change_request_says_what_to_change(self) -> "ApprovalDecision":
        if self.change_requested and (self.approved or not self.comment.strip()):
            raise ValueError("a change request is not an approval and says what to change")
        if self.try_healing and (self.approved or self.change_requested or self.file_bugs):
            raise ValueError("trying a repair neither approves the tests nor requests changes")
        if self.file_bugs and (self.approved or self.change_requested):
            raise ValueError("filing bugs neither approves the tests nor requests changes")
        ids = [i for b in self.file_bugs for i in b.scenario_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("a scenario belongs to one bug")
        return self


class ClarificationAnswer(Artifact):  # what a human sends to resume, ONE per question
    answer: str = Field(min_length=1, max_length=500)
    reviewer: str = Field(min_length=1)


class Clarification(Artifact):  # stored: question + answer + who answered
    question: str
    answer: str
    reviewer: str


class ModelUsage(Artifact):  # one per model call
    node: str
    prompt_version: str  # RenderedPrompt.version_id
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = None  # None = provider didn't report it (Ollama today)
    cache_write_tokens: int | None = None  # both are part of input_tokens
    load_ms: int | None = None  # Ollama: large = model was (re)loaded, cold cache


class NodeEvent(Artifact):  # audit trail, one per node run
    node: str
    detail: str = ""


class WorkflowState(BaseModel):
    model_config = ConfigDict(extra="forbid")  # not frozen: LangGraph builds new ones

    run_id: str
    story_id: str
    story: str
    focus: str = ""  # "What to cover": the part of the story to test; "": all of it
    # "execution": the run started at the execution node (--execute); the page before a
    # failure then comes from the snapshot store (D85), not the run's exploration snapshots
    entry: Literal["story", "execution"] = "story"
    requirement: RequirementSpec | None = None
    clarifications: tuple[Clarification, ...] = ()
    clarification_rounds: int = 0
    prompt_versions: dict[str, str] = {}  # agent -> RenderedPrompt.version_id (set by the CLI)
    plan: TestPlan | None = None
    # automation repo analysis (optional): what the team's repo has, and the approved plan
    repo_profile: RepoProfile | None = None
    change_plan: ChangePlan | None = None
    change_plan_approval: ApprovalDecision | None = None
    # what reviewers asked to change in the plan, oldest first (at most MAX_CHANGE_PLAN_CHANGES),
    # and why the last request changed nothing ("" when it did)
    change_plan_requests: tuple[str, ...] = ()
    change_plan_problem: str = ""
    # after the run is green: the planned files in the repo's conventions (approved, written)
    repo_changes: RepoChanges | None = None
    repo_changes_approval: ApprovalDecision | None = None
    repo_write: RepoWriteResult | None = None
    repo_check: RepoCheck | None = None  # the written tests, run before the commit
    # the exploration subgraph's drafts, in the plan's order; empty when it is off. A scenario
    # it could not draft is missing: the tests are then written from the plan alone
    test_cases: tuple[AutomationTestCase, ...] = ()
    scripts: tuple[GeneratedScript, ...] = ()
    pages: tuple[GeneratedPage, ...] = ()  # page objects the scripts use (approved with them)
    repo_suite: RepoSuite | None = None  # --repo-tests: the team repo's tests instead
    script_approval: ApprovalDecision | None = None
    # the reviewers' change requests for the tests, oldest first: those from "Review the
    # tests" (at most MAX_SCRIPT_CHANGES) and from "Review the failed run", with the failures
    # (at most MAX_FAILURE_CHANGES), in one list so the writer reads them in order
    script_change_requests: tuple[str, ...] = ()
    # the ones of them sent from "Review the failed run" (review_failures), oldest first
    failure_change_requests: tuple[str, ...] = ()
    # approved: the failing tests go on to the repository steps as they are (D117)
    failure_review: ApprovalDecision | None = None
    # pages that contradicted a value the plan expects, as the writer reported them
    expectation_mismatches: tuple[ExpectationMismatch, ...] = ()
    # planned tests that are not there; each writing replaces its own, those not explored stay
    dropped_tests: tuple[DroppedTest, ...] = ()
    execution: ExecutionResult | None = None
    diagnoses: tuple[FailureDiagnosis, ...] = ()
    patches: tuple[HealingPatch, ...] = ()
    assertion_patches: tuple[AssertionPatch, ...] = ()  # D99
    heal_failures: tuple[HealFailure, ...] = ()
    heal_approval: ApprovalDecision | None = None
    heal_rounds: int = 0
    quality: QualityReport | None = None
    # Step 11 (D61-D64)
    story_key: str | None = None  # set when the story came from Jira (--jira KAN-7)
    sources: tuple[StorySource, ...] = ()  # every source the story was built from, in order
    seed_facts: tuple[SeedFact, ...] = ()
    # approved at "Review the tests" (from expectation_mismatches), waiting to be filed
    mismatch_bugs: tuple[DefectDraft, ...] = ()
    defect_drafts: tuple[DefectDraft, ...] = ()
    defect_approval: ApprovalDecision | None = None
    filed_defects: tuple[FiledDefect, ...] = ()
    # "Review the failing tests" (D116): the bugs were filed after the run; may the tests that
    # fail because of them go on to the repository? None: not asked
    failing_tests_approval: ApprovalDecision | None = None
    commit_draft: CommitDraft | None = None
    commit_approval: ApprovalDecision | None = None
    commit: CommitResult | None = None
    # server mode: the draft pull request opened for "Review the repository changes"
    pull_request: OpenedPullRequest | None = None
    trace_url: str | None = None  # Step 12: the Langfuse trace of this run (when tracing)
    # Reducer: node updates are APPENDED, not replaced. A list, not a tuple: msgpack restores
    # tuples as lists, and operator.add(list, tuple) would raise on the first resume.
    events: Annotated[list[NodeEvent], operator.add] = []
    usage: Annotated[list[ModelUsage], operator.add] = []  # reducer: a list, as for events
    tool_calls: Annotated[list[ToolCall], operator.add] = []  # Step 6: exploration trace
    # Step 12: every run's result (run 1, the re-run after a heal, ...) for the report
    run_history: Annotated[list[ExecutionResult], operator.add] = []


# Every model stored in a checkpoint. graph.make_checkpointer() allow-lists exactly these;
# test_state.py fails if you add a model to this module and forget it here.
STATE_TYPES: tuple[type[BaseModel], ...] = (
    WorkflowState,
    ExpectationMismatch,
    DroppedTest,
    MismatchBug,
    StorySource,
    AcceptanceCriterion,
    Question,
    RequirementDraft,
    RequirementSpec,
    ClarificationAnswer,
    Clarification,
    ModelUsage,
    ScenarioDraft,
    TestDesignDraft,
    Scenario,
    TestPlan,
    AutomationTestCase,
    RepoPageObject,
    RepoFixture,
    RepoSpec,
    RepoProfile,
    ChangeItem,
    ChangePlanDraft,
    ChangePlan,
    RepoFileChange,
    RepoChanges,
    RepoWriteResult,
    RepoCheck,
    PullRequestDraft,
    OpenedPullRequest,
    RepoTest,
    RepoSuite,
    ScriptDraft,
    Locator,
    LocatorSpec,
    PageElement,
    ActionStep,
    PageAction,
    PageModel,
    AutomationDraft,
    ToolCall,
    GeneratedScript,
    GeneratedPage,
    TestOutcome,
    ExecutionResult,
    DiagnosisDraft,
    FailureDiagnosis,
    ElementChoice,
    HealingPatch,
    AssertionPatch,
    HealFailure,
    QualityReport,
    SeedFact,
    DefectDraft,
    FiledDefect,
    CommitFile,
    CommitDraft,
    CommitResult,
    ApprovalDecision,
    NodeEvent,
)


# What a model ANSWERS in, never stored: to_draft() converts it before it enters the state,
# so these are not checkpoint types.
ANSWER_FORMATS: tuple[type[BaseModel], ...] = (
    RepoFileText,  # repo_write, one file at a time: becomes a RepoFileDraft
    RepoFileDraft,  # repo_write: checked and hashed into RepoChanges, never stored
    RepoChangesDraft,
    OllamaLocator,
    OllamaLocatorSpec,
    OllamaPageElement,
    OllamaPageModel,
    OllamaAutomationDraft,
    ScriptRepair,  # automation repair rounds: merged into the draft, never stored
    OllamaScriptRepair,
    HostedScriptRepair,
    HostedLocator,
    HostedLocatorSpec,
    HostedPageElement,
    HostedPageModel,
    HostedAutomationDraft,
)
