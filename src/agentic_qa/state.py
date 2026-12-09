"""Typed artifacts passed between agents, and the workflow state that carries them."""

import operator
import re
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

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
    criterion_ids: tuple[CriterionId, ...] = Field(min_length=1)
    preconditions: tuple[Line, ...] = ()
    steps: tuple[Line, ...] = Field(min_length=1, max_length=12)
    expected: tuple[Line, ...] = Field(min_length=1, max_length=6)
    test_data: tuple[Line, ...] = ()


class TestDesignDraft(Artifact):
    """What the MODEL returns: the scenarios of one plan."""

    __test__ = False  # pytest: this is not a test class
    scenarios: tuple[ScenarioDraft, ...] = Field(min_length=1, max_length=20)


class Scenario(Artifact):
    id: str = Field(pattern=r"^SC-\d+$")
    title: str
    kind: ScenarioKind
    criterion_ids: tuple[str, ...] = Field(min_length=1)  # traceability: scenario → AC
    preconditions: tuple[str, ...] = ()
    steps: tuple[str, ...] = Field(min_length=1)
    expected: tuple[str, ...] = Field(min_length=1)
    test_data: tuple[str, ...] = ()


class TestPlan(Artifact):
    __test__ = False  # pytest: this is not a test class
    story_id: str
    scenarios: tuple[Scenario, ...] = Field(min_length=1)

    def coverage(self) -> dict[str, tuple[str, ...]]:
        """AC id -> ids of the scenarios that check it (the traceability matrix)."""
        out: dict[str, list[str]] = {}
        for s in self.scenarios:
            for c in s.criterion_ids:
                out.setdefault(c, []).append(s.id)
        return {k: tuple(v) for k, v in out.items()}


ScenarioId = Annotated[str, StringConstraints(pattern=r"^SC-\d+$")]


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
RESERVED_MEMBERS = frozenset({"page", "goto", "constructor"})


_STRATEGY_FIELDS: tuple[LocatorStrategy, ...] = (
    "role", "text", "label", "placeholder", "alt_text", "title", "test_id"
)  # fmt: skip


class Locator(Artifact):
    """ONE getBy… call, written the way Playwright reads: exactly one of the strategy keys,
    plus `name` for a role. {"role": "button", "name": "Login"} -> getByRole('button',
    { name: 'Login', exact: true }); {"label": "Username"}; {"test_id": "cart-badge"}.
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
    e.g. getByRole('article').filter({ has: getByRole('heading', { name: 'Coffee Mug',
    exact: true }) }).getByRole('button', { name: 'Add to basket', exact: true })"""

    target: Locator
    within: Locator | None = None  # the container, e.g. role article
    within_has_text: LocatorText | None = None
    within_has: Locator | None = None
    has_text: LocatorText | None = None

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
    op: Literal["click", "fill", "check", "uncheck", "select_option"]
    arg: Member | None = None  # a parameter of the action; required for fill/select_option


class PageAction(Artifact):
    name: Member  # login
    params: tuple[Member, ...] = Field(default=(), max_length=6)  # ("username", "password")
    steps: tuple[ActionStep, ...] = Field(min_length=1, max_length=10)


class PageModel(Artifact):
    """One page object, as data. No assertions anywhere (D50): a page object only finds
    elements and acts on them; specs check results."""

    name: str = Field(pattern=r"^[A-Z][A-Za-z0-9]{0,39}Page$")  # LoginPage
    url_path: str = Field(pattern=r"^/[A-Za-z0-9/_-]*$")  # goto(): relative, no query
    elements: tuple[PageElement, ...] = Field(min_length=1, max_length=30)
    actions: tuple[PageAction, ...] = Field(default=(), max_length=10)

    @model_validator(mode="after")
    def _consistent(self) -> "PageModel":
        elements = [e.name for e in self.elements]
        actions = [a.name for a in self.actions]
        names = elements + actions
        if dupes := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"{self.name}: names used twice: {', '.join(dupes)}")
        if reserved := sorted(set(names) & RESERVED_MEMBERS):
            raise ValueError(f"{self.name}: reserved names: {', '.join(reserved)}")
        for action in self.actions:
            where = f"{self.name}.{action.name}"
            if len(set(action.params)) != len(action.params):
                raise ValueError(f"{where}: a parameter is listed twice")
            used: set[str] = set()
            for step in action.steps:
                if step.element not in elements:
                    raise ValueError(f"{where}: unknown element {step.element!r}")
                needs_arg = step.op in {"fill", "select_option"}
                if needs_arg and step.arg is None:
                    raise ValueError(f"{where}: {step.op} needs an arg")
                if not needs_arg and step.arg is not None:
                    raise ValueError(f"{where}: {step.op} takes no arg")
                if step.arg is not None:
                    if step.arg not in action.params:
                        raise ValueError(f"{where}: {step.arg!r} is not a parameter")
                    used.add(step.arg)
            if unused := [p for p in action.params if p not in used]:
                raise ValueError(f"{where}: unused parameters: {', '.join(unused)}")
        return self

    @property
    def fixture(self) -> str:
        """The fixture a spec asks for: LoginPage -> loginPage."""
        return self.name[0].lower() + self.name[1:]

    @property
    def path(self) -> str:
        """LoginPage -> pages/login.page.ts; ProductDetailsPage -> pages/product-details.page.ts"""
        stem = re.sub(r"(?<!^)(?=[A-Z])", "-", self.name.removesuffix("Page")).lower()
        return f"pages/{stem}.page.ts"


class AutomationDraft(Artifact):
    """What the MODEL returns: the page objects (data) and one spec per scenario (code)."""

    pages: tuple[PageModel, ...] = Field(min_length=1, max_length=10)
    scripts: tuple[ScriptDraft, ...] = Field(min_length=1, max_length=20)


class ToolCall(Artifact):
    """One browser tool call made while exploring (rule 4: every answer is traceable)."""

    name: str
    args: str  # JSON as the model sent it: the placeholder, never the password
    result_excerpt: str = Field(max_length=500)


class GeneratedScript(Artifact):
    path: str = Field(pattern=r"^[a-z0-9-]+\.spec\.ts$")  # a bare file name: no "/", no ".."
    scenario_ids: tuple[str, ...] = Field(min_length=1)
    code: str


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

    @property
    def healable(self) -> bool:
        return self.category in HEALABLE and self.heal_blocked is None

    def may_heal(self, min_confidence: float) -> bool:
        """D40: the router's (and the healer's) predicate. Code, never the model."""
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


class SeedFact(Artifact):
    """What the read-only ShopFlow DB server (D63) says about a username a test uses."""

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


class FiledDefect(Artifact):
    fingerprint: str
    key: str  # KAN-41
    created: bool  # False: an issue with this fingerprint label existed already (dedup)
    linked_to: str | None = None


class CommitFile(Artifact):
    path: str = Field(pattern=r"^[a-z0-9-]+(/[a-z0-9.-]+)+$")  # inside the story folder
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CommitDraft(Artifact):
    """One commit of the approved specs + page objects into the test repo (D62)."""

    branch: str = Field(pattern=r"^agentic-qa/[0-9a-f]{32}$")
    message: str = Field(min_length=1, max_length=500)
    files: tuple[CommitFile, ...] = Field(min_length=1)


class CommitResult(Artifact):
    branch: str
    files: tuple[str, ...]
    detail: str = Field(max_length=500)  # the server's answer to git_commit


class ApprovalDecision(Artifact):  # what a human sends to resume
    approved: bool
    reviewer: str = Field(min_length=1)
    comment: str = ""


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
    load_ms: int | None = None  # Ollama: large = model was (re)loaded, cold cache


class NodeEvent(Artifact):  # audit trail, one per node run
    node: str
    detail: str = ""


class WorkflowState(BaseModel):
    model_config = ConfigDict(extra="forbid")  # not frozen: LangGraph builds new ones

    run_id: str
    story_id: str
    story: str
    requirement: RequirementSpec | None = None
    clarifications: tuple[Clarification, ...] = ()
    clarification_rounds: int = 0
    prompt_versions: dict[str, str] = {}  # agent -> RenderedPrompt.version_id (set by the CLI)
    plan: TestPlan | None = None
    scripts: tuple[GeneratedScript, ...] = ()
    pages: tuple[GeneratedPage, ...] = ()  # page objects the scripts use (approved with them)
    script_approval: ApprovalDecision | None = None
    execution: ExecutionResult | None = None
    diagnoses: tuple[FailureDiagnosis, ...] = ()
    patches: tuple[HealingPatch, ...] = ()
    heal_failures: tuple[HealFailure, ...] = ()
    heal_approval: ApprovalDecision | None = None
    heal_rounds: int = 0
    quality: QualityReport | None = None
    # Step 11 (D61-D64)
    story_key: str | None = None  # set when the story came from Jira (--jira KAN-7)
    sources: tuple[StorySource, ...] = ()  # every source the story was built from, in order
    seed_facts: tuple[SeedFact, ...] = ()
    defect_drafts: tuple[DefectDraft, ...] = ()
    defect_approval: ApprovalDecision | None = None
    filed_defects: tuple[FiledDefect, ...] = ()
    commit_draft: CommitDraft | None = None
    commit_approval: ApprovalDecision | None = None
    commit: CommitResult | None = None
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
