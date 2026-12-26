"""Self-Healing Agent (Step 9, self-healing.md): repair a locator broken by benign UI drift,
never a product bug, and only with a human's approval.

Per healable diagnosis (D40 predicate, at most APP_MAX_HEALS, D46):
1. locate the old element: error locator text AND error location agree (§4.0)
2. discovery probe: the failing test re-runs with a fixture that lists test ids at the
   failure point; it must fail the SAME way (§4.2)
3. phase A: code scores the page's elements; the model picks among code's top 5 only when
   there is no clear winner (D41)
4. phase B: candidates for that element, by Playwright's preference order (§3.4)
5. count probe: each candidate's count() at the failure point; choose (D43)
6. patch a COPY: one element's LocatorSpec, re-rendered; scope checks (§4.4)
7. gate the copy, re-run EVERY spec that uses the page object: all must pass
-> HealingPatch. Anything else -> HealFailure (stage + reason) for the human and Step 10.

A wrong ASSERTION (D99) is repaired only when the snapshot at the failure proves that the page
shows the expected state (healing.assertions): no model, same gate, re-run and approval.

The model returns data (ElementChoice), never code; every locator is rendered by code.
"""

import difflib
import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from ollama import ResponseError

from agentic_qa.agents.automation import scenario_lines
from agentic_qa.agents.execution import RepoRunner
from agentic_qa.agents.messages import block
from agentic_qa.analysis.facts import (
    find_scenario,
    printed_locator,
    read_page_at_failure,
)
from agentic_qa.automation.gate import GateResult, run_gate
from agentic_qa.automation.pages import render_locator
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.automation_repo.locators import (
    RepoElement,
    RepoPatchError,
    check_repo_patch,
    elements_of,
    parse_page_file,
    patch_source,
)
from agentic_qa.automation_repo.suite import (
    copy_run,
    importers,
    page_files,
    repo_run_dir,
    spec_path,
)
from agentic_qa.engine.config import EngineConfig
from agentic_qa.execution.repo_runner import run_repo_playwright
from agentic_qa.execution.report import parse_report
from agentic_qa.execution.runner import RunOutput, run_playwright
from agentic_qa.graph import Node, Update
from agentic_qa.healing import probe
from agentic_qa.healing.aria import is_full_page
from agentic_qa.healing.assertions import AssertionFix, apply_fix, find_fix
from agentic_qa.healing.assertions import diff as spec_diff
from agentic_qa.healing.candidates import Candidate, candidates, choose
from agentic_qa.healing.locate import NotFound, OldElement, locate
from agentic_qa.healing.match import Discovered, Scored, Target, clear_winner, old_nodes, rank
from agentic_qa.healing.patch import (
    PatchError,
    affected_specs,
    check_scope,
    diff,
    patched_page,
)
from agentic_qa.healing.repo import locate_repo, repo_gate
from agentic_qa.llm import for_structured_output, usage_from
from agentic_qa.snapshots.store import old_pages_for
from agentic_qa.state import (
    AssertionPatch,
    ElementChoice,
    FailureDiagnosis,
    GeneratedPage,
    GeneratedScript,
    HealFailure,
    HealingPatch,
    HealStage,
    LocatorSpec,
    ModelUsage,
    NodeEvent,
    RepoSuite,
    RepoTest,
    TestOutcome,
    WorkflowState,
)

NODE = "self_healing"
MODEL_PICK_FACTOR = 0.8  # §4.3: the model had to pick the element
# §4.3: a container scope was needed, or the test only got further (D54)
REFINED_MAX_CONFIDENCE = 0.6
# the re-run's "element(s) not found" / "waiting for": the next drift, not a new problem
_NOT_FOUND = re.compile(r"element\(s\) not found|waiting for (getBy|locator)", re.I)
MAX_ERROR_CHARS = 1000
Runner = Callable[[Path, EngineConfig], RunOutput]
Gate = Callable[[Path, Sequence[GeneratedScript], EngineConfig], GateResult]
RepoGate = Callable[[Path, Sequence[str], EngineConfig], GateResult]
Structured = Runnable[Any, Any]


class SelfHealingError(RuntimeError):
    """The node ran without an execution result (graph wiring is broken)."""


class _Stop(Exception):  # noqa: N818 (internal control flow: one heal stops at a stage)
    def __init__(self, stage: HealStage, reason: str) -> None:
        super().__init__(reason)
        self.stage = stage
        self.reason = reason


def choice_message(
    old: OldElement, ranked: Sequence[Scored], before: str, scenario: str, page: str
) -> str:
    """Run data only (the system prompt stays byte-identical)."""
    target = old.element.locator
    used = f"{old.op}()" if old.op else (old.matcher or "used")
    if old.expected is not None:
        used = f"{old.matcher}('{old.expected}')"
    lines = [
        f"Element that broke: {old.qualified}",
        f"Meaning: {old.element.meaning or '(not given)'}",
        f"Old locator: {render_locator(target, 'page')}",
        f"The test does: {used}",
        f"On the page the test was written from: {before or '(not found)'}",
        block("scenario", scenario or "(not available)"),
        block(
            "candidates",
            "\n".join(f"{s.target.describe()}  [code score {s.score}]" for s in ranked),
        ),
        block("page_at_failure", page),
    ]
    return "\n\n".join(lines)


def pick_with_model(
    structured: Structured,
    system: SystemMessage,
    message: str,
    refs: set[str],
    prompt: RenderedPrompt,
) -> tuple[str | None, str, list[ModelUsage]]:
    """At most 2 calls. Returns (ref or None, reason, usage). A ref code didn't list is
    refused, never used."""
    messages: list[BaseMessage] = [system, HumanMessage(message)]
    usage: list[ModelUsage] = []
    for _ in (1, 2):
        try:
            out = cast(dict[str, Any], structured.invoke(messages))
        except ResponseError:  # Ollama stopped the answer: no repair, the run goes on
            messages.append(HumanMessage("Your last answer was cut off. Answer again, shorter."))
            continue
        usage.append(
            usage_from(cast(AIMessage, out["raw"]), node=NODE, prompt_version=prompt.version_id)
        )
        choice = out["parsed"]
        if not isinstance(choice, ElementChoice):
            error = str(out["parsing_error"])[:MAX_ERROR_CHARS]
            retry = f"Your answer did not match the schema: {error}\nAnswer again."
        elif choice.ref is None or choice.ref in refs:
            return choice.ref, choice.reason, usage
        else:
            retry = f"{choice.ref!r} is not one of {sorted(refs)}. Answer with one of them or null."
        messages.append(HumanMessage(retry))
    return None, "no valid answer", usage


def rerun_check(
    results: Sequence[TestOutcome],
    failing: str,
    before: dict[str, str],
    old_printed: str,
    new_printed: str,
) -> tuple[list[str], dict[str, str]]:
    """§4.4 re-run, for every spec that uses the patched page object. Returns (problems,
    per-test result for the human).
    - the test that triggered the heal must pass, or now fail at ANOTHER missing element
      further on (a second drift in the same test, healed in the next round: D54)
    - a test that passed in run N must still pass (the patch broke nothing)
    - a test that failed in run N may still fail further on, never at the patched element"""
    problems: list[str] = []
    shown: dict[str, str] = {}
    for o in results:
        at = printed_locator(o.error)
        shown[o.test_id] = o.status if o.status == "passed" else f"{o.status} at {at}"
        if o.status == "passed":
            continue
        if before.get(o.test_id) == "passed":
            problems.append(f"{o.test_id} passed before and now {o.status}")
        elif at in {old_printed, new_printed}:
            problems.append(f"{o.test_id} still fails at the patched element")
        elif o.test_id == failing and not _NOT_FOUND.search(o.error or ""):
            problems.append(f"{o.test_id} now fails for another reason: {at}")
    return problems, shown


@dataclass(frozen=True)
class Patched:
    """A patched COPY that passed its gate, and its re-run (§4.4)."""

    page_path: str
    diff: str
    page_code: str
    affected: tuple[str, ...]  # spec files that use the patched page object
    expected: int  # how many tests the re-run must report
    results: tuple[TestOutcome, ...]


MAX_ASSERTIONS = 5  # wrong assertions repaired in one test, one run each


class HealSuite(Protocol):
    """Where the tests live: generated run folders, or a team-repo copy (D90)."""

    folder: Path

    def locate(self, outcome: TestOutcome) -> OldElement: ...

    def ready(self, outcome: TestOutcome) -> None: ...

    def probe(
        self, outcome: TestOutcome, stage: str, rendered: Sequence[str]
    ) -> tuple[TestOutcome | None, RunOutput]: ...

    def patch(self, outcome: TestOutcome, old: OldElement, spec: LocatorSpec) -> Patched: ...


class GeneratedSuite:
    """The agent's own run folder: page objects are PageModel data, rendered by code."""

    def __init__(
        self, settings: EngineConfig, state: WorkflowState, run: Runner, gate: Gate
    ) -> None:
        self.settings, self.state, self.run, self.gate = settings, state, run, gate
        self.folder = run_dir(settings, state.run_id)

    def locate(self, outcome: TestOutcome) -> OldElement:
        return locate(outcome, self.state.scripts, self.state.pages)

    def script(self, outcome: TestOutcome) -> GeneratedScript:
        script = next((s for s in self.state.scripts if outcome.test_id in s.scenario_ids), None)
        if script is None:
            raise _Stop("locate", "no approved spec for this test")
        return script

    def ready(self, outcome: TestOutcome) -> None:
        self.script(outcome)

    def run_spec(self, outcome: TestOutcome, script: GeneratedScript) -> tuple[Path, TestOutcome]:
        """Gate and run one patched spec in its own copy (D99)."""
        folder = probe.healing_dir(self.settings, self.state.run_id, outcome.test_id, "assertion")
        probe.write_copy(folder, [script], self.state.pages)
        gated = self.gate(folder, [script], self.settings)
        if not gated.ok:
            raise _Stop("gate", f"{gated.stage}: {gated.errors}"[:MAX_ERROR_CHARS])
        again = probe.outcome_of(self.run(folder, self.settings), folder)
        if again is None:
            raise _Stop("rerun", "the patched spec gave no result")
        return folder, again

    def probe(
        self, outcome: TestOutcome, stage: str, rendered: Sequence[str]
    ) -> tuple[TestOutcome | None, RunOutput]:
        folder = probe.healing_dir(self.settings, self.state.run_id, outcome.test_id, stage)
        fixtures = probe.probe_fixtures(rendered, discover=stage == "discover")
        probe.write_copy(folder, [self.script(outcome)], self.state.pages, fixtures)
        out = self.run(folder, self.settings)
        return probe.outcome_of(out, folder), out

    def patch(self, outcome: TestOutcome, old: OldElement, spec: LocatorSpec) -> Patched:
        if old.page is None:
            raise _Stop("locate", "not a generated page object")
        new_page = patched_page(old.page, old.element.name, spec)
        try:
            check_scope(old.page, new_page, old.element.name)
        except PatchError as exc:
            raise _Stop("candidates", str(exc)) from exc
        script = self.script(outcome)
        affected = affected_specs(self.state.scripts, old.page, script.path)
        pages = [new_page if p.path == new_page.path else p for p in self.state.pages]
        folder = probe.healing_dir(self.settings, self.state.run_id, outcome.test_id, "patched")
        probe.write_copy(folder, affected, pages)
        gated = self.gate(folder, affected, self.settings)
        if not gated.ok:
            raise _Stop("gate", f"{gated.stage}: {gated.errors}"[:MAX_ERROR_CHARS])
        out = self.run(folder, self.settings)
        try:
            results = parse_report(out.report or {}, folder)
        except ValueError as exc:
            raise _Stop("rerun", str(exc)) from exc
        return Patched(
            page_path=old.page.path,
            diff=diff(old.page, new_page),
            page_code=new_page.code,
            affected=tuple(s.path for s in affected),
            expected=len(affected),
            results=results,
        )


class TeamRepoSuite:
    """The team repo's copy (--repo-tests): page objects parsed from their constructors."""

    def __init__(
        self, settings: EngineConfig, state: WorkflowState, run: RepoRunner, gate: RepoGate
    ) -> None:
        if state.repo_suite is None:
            raise SelfHealingError("TeamRepoSuite without a repo suite")
        self.settings, self.state, self.run, self.gate = settings, state, run, gate
        self.suite = state.repo_suite
        self.folder = repo_run_dir(settings, state.run_id)
        self.elements = elements_of(page_files(self.folder))
        self.found: dict[str, RepoElement] = {}

    def _read(self, path: str) -> str:
        target = (self.folder / path).resolve()
        if not target.is_relative_to(self.folder) or not target.is_file():
            raise NotFound(f"{path} is not a file of the repo copy")
        return target.read_text(encoding="utf-8")

    def _test(self, outcome: TestOutcome) -> RepoTest:
        test = next((t for t in self.suite.tests if t.test_id == outcome.test_id), None)
        if test is None:
            raise _Stop("locate", "not a selected repo test")
        return test

    def locate(self, outcome: TestOutcome) -> OldElement:
        old, element = locate_repo(outcome, self.elements, self._read)
        self.found[outcome.test_id] = element
        return old

    def ready(self, outcome: TestOutcome) -> None:
        self._test(outcome)

    def _run(self, folder: Path, tests: Sequence[RepoTest]) -> tuple[RunOutput, RepoSuite]:
        subset = self.suite.model_copy(update={"tests": tuple(tests)})
        return self.run(folder, self.settings, subset), subset

    def probe(
        self, outcome: TestOutcome, stage: str, rendered: Sequence[str]
    ) -> tuple[TestOutcome | None, RunOutput]:
        folder = probe.healing_dir(self.settings, self.state.run_id, outcome.test_id, stage)
        copy_run(self.folder, folder, probe.probe_body(rendered, discover=stage == "discover"))
        out, subset = self._run(folder, [self._test(outcome)])
        try:
            again = parse_report(out.report or {}, folder, repo=subset)
        except ValueError:
            return None, out
        return (again[0] if len(again) == 1 else None), out

    def patch(self, outcome: TestOutcome, old: OldElement, spec: LocatorSpec) -> Patched:
        element = self.found[outcome.test_id]
        source = self._read(element.page_path)
        new_source = patch_source(source, element, spec)
        try:
            check_repo_patch(element.page_path, source, new_source, element, spec)
        except RepoPatchError as exc:
            raise _Stop("candidates", str(exc)) from exc
        folder = probe.healing_dir(self.settings, self.state.run_id, outcome.test_id, "patched")
        copy_run(self.folder, folder)
        (folder / element.page_path).write_text(new_source, encoding="utf-8")
        gated = self.gate(folder, [element.page_path], self.settings)
        if not gated.ok:
            raise _Stop("gate", f"{gated.stage}: {gated.errors}"[:MAX_ERROR_CHARS])
        test = self._test(outcome)
        users = importers(self.folder, self.suite, element.page_path)
        affected = [test, *(t for t in users if t != test)]
        out, subset = self._run(folder, affected)
        try:
            results = parse_report(out.report or {}, folder, repo=subset)
        except ValueError as exc:
            raise _Stop("rerun", str(exc)) from exc
        text = "".join(
            difflib.unified_diff(
                source.splitlines(keepends=True),
                new_source.splitlines(keepends=True),
                fromfile=f"a/{element.page_path}",
                tofile=f"b/{element.page_path}",
                n=0,
            )
        )
        return Patched(
            page_path=element.page_path,
            diff=text,
            page_code=new_source,
            affected=tuple(dict.fromkeys(spec_path(self.folder, t) for t in affected)),
            expected=len(affected),
            results=results,
        )


class Healer:
    """One round of healing for one run. Holds the seams (suite, model)."""

    def __init__(
        self,
        settings: EngineConfig,
        state: WorkflowState,
        suite: HealSuite,
        structured: Structured | None,
        system: SystemMessage | None,
        prompt: RenderedPrompt | None,
    ) -> None:
        self.settings = settings
        self.state = state
        self.suite = suite
        self.structured = structured
        self.system = system
        self.prompt = prompt
        self.folder = suite.folder
        self.usage: list[ModelUsage] = []

    def _old_pages(self, outcome: TestOutcome) -> tuple[str, ...]:
        """D45: the pages the test passed on. --execute runs: the newest stored snapshots of
        the failing URL (D85), else the run's exploration snapshots."""
        return old_pages_for(self.settings.snapshots_dir, self.state, outcome, self.folder)

    def _before(self) -> dict[str, str]:
        outcomes = self.state.execution.outcomes if self.state.execution else ()
        return {o.test_id: o.status for o in outcomes}

    # -- the probe runs ------------------------------------------------------------------
    def _probe(
        self, outcome: TestOutcome, old: OldElement, stage: str, rendered: Sequence[str]
    ) -> dict[str, Any]:
        again, out = self.suite.probe(outcome, stage, rendered)
        same = (
            again is not None
            and again.status in {"failed", "timedOut"}
            and printed_locator(again.error) == old.error_locator
            and again.error_location == outcome.error_location
        )
        stop: HealStage = "discover" if stage == "discover" else "count"
        if not same:  # §4.2 same-failure check: counts from another place are worthless
            seen = (
                "passed"
                if again is not None and again.status == "passed"
                else (
                    f"{printed_locator(again.error) if again else None} at "
                    f"{again.error_location if again else None}"
                )
            )
            raise _Stop(stop, f"the probe did not fail the same way (got {seen})")
        data = probe.annotation(out.report)
        if data is None:
            raise _Stop(stop, "the probe recorded nothing")
        return data

    def element_of(self, outcome: TestOutcome) -> str | None:
        try:
            return self.suite.locate(outcome).qualified
        except NotFound:
            return None

    # -- one wrong assertion (D99) ---------------------------------------------------------
    def heal_assertion(self, outcome: TestOutcome) -> AssertionPatch:
        """Replace the failing assertion in a COPY and run it. A second wrong assertion in the
        same test shows only now: it needs its own proof from its own failure snapshot."""
        if not isinstance(self.suite, GeneratedSuite):
            raise _Stop("predicate", "assertions of the team repo's own tests are not changed")
        script = original = self.suite.script(outcome)
        scenario = find_scenario(outcome, self.state.plan)
        text = "\n".join(scenario_lines(scenario)) if scenario else ""
        fixes: list[AssertionFix] = []
        now, folder = outcome, self.folder
        while now.status != "passed":
            page = read_page_at_failure(now, folder)
            fix = find_fix(now, [script], self.state.pages, page, text)
            if fix is None:
                where = f"{now.error_location}: {(now.error or now.status)[:300]}"
                raise _Stop("rerun", f"the snapshot proves no fix for {where}")
            if len(fixes) == MAX_ASSERTIONS:
                raise _Stop("rerun", f"more than {MAX_ASSERTIONS} wrong assertions")
            fixes.append(fix)
            script = apply_fix(script, fix)
            folder, now = self.suite.run_spec(outcome, script)
        return AssertionPatch(
            test_id=outcome.test_id,
            spec_path=script.path,
            old=tuple(f.old.strip() for f in fixes),
            new=tuple(f.new.strip() for f in fixes),
            proof=tuple(f.proof for f in fixes),
            old_code=original.code,
            new_code=script.code,
            diff=spec_diff(original, script),
            criterion_ids=scenario.criterion_ids if scenario else (),
        )

    # -- one heal ------------------------------------------------------------------------
    def heal(self, d: FailureDiagnosis, outcome: TestOutcome) -> HealingPatch:
        if d.signal != "element_missing":
            raise _Stop("predicate", f"signal {d.signal}: only a missing element is healed")
        try:
            old = self.suite.locate(outcome)
        except NotFound as exc:
            raise _Stop("locate", str(exc)) from exc
        page_now = read_page_at_failure(outcome, self.folder)
        if not page_now or not is_full_page(page_now):
            raise _Stop("locate", "no page snapshot at the failure (D42)")
        self.suite.ready(outcome)

        data = self._probe(outcome, old, "discover", [])
        found: list[Discovered] = probe.discovered(data)

        old_pages = self._old_pages(outcome)
        ranked = rank(old, page_now, found, old_pages)
        target, picked_by_model, reason = self._pick(old, ranked, page_now, outcome, old_pages)

        offered: list[Candidate] = candidates(target, found)
        if not offered:
            raise _Stop("candidates", f"no locator can be built for {target.describe()}")
        rendered = [c.rendered for c in offered]
        counts = probe.counts(self._probe(outcome, old, "count", rendered), rendered)
        chosen = choose(offered, counts, old.element.locator.target.strategy)
        if chosen is None:
            raise _Stop("count", f"no candidate is unique: {counts}")

        patched = self.suite.patch(outcome, old, chosen.spec)
        problems, rerun = rerun_check(
            patched.results,
            outcome.test_id,
            self._before(),
            old.error_locator,
            render_locator(chosen.spec, ""),
        )
        if problems or len(patched.results) < patched.expected:
            raise _Stop("rerun", f"the patched copy: {problems or 'missing tests'}")

        confidence = d.confidence * (MODEL_PICK_FACTOR if picked_by_model else 1.0)
        if chosen.refined or rerun.get(outcome.test_id) != "passed":
            confidence = min(confidence, REFINED_MAX_CONFIDENCE)
        if not old_pages and self.state.entry == "execution":  # D92: no page before
            confidence = min(confidence, REFINED_MAX_CONFIDENCE)
            reason += f" (no previous snapshot of {outcome.failure_url or 'the failing page'})"
        scenario = find_scenario(outcome, self.state.plan)
        return HealingPatch(
            test_id=outcome.test_id,
            page_path=patched.page_path,
            element=old.qualified,
            old_spec=old.element.locator,
            new_spec=chosen.spec,
            old_locator=render_locator(old.element.locator, "page"),
            new_locator=chosen.rendered,
            strategy=chosen.strategy,
            probe_counts=counts,
            affected_specs=patched.affected,
            rerun=rerun,
            diff=patched.diff,
            page_code=patched.page_code,
            model_picked=picked_by_model,
            criterion_ids=scenario.criterion_ids if scenario else (),
            confidence=round(confidence, 3),
            rationale=f"{d.category}: {reason}"[:600],
        )

    def _pick(
        self,
        old: OldElement,
        ranked: Sequence[Scored],
        page_now: str,
        outcome: TestOutcome,
        old_pages: Sequence[str],
    ) -> tuple[Target, bool, str]:
        if not ranked:
            raise _Stop("match", "no element on the page can take the test's action")
        if (winner := clear_winner(ranked)) is not None:
            return winner, False, "code: " + "; ".join(ranked[0].why)
        if self.structured is None or self.system is None or self.prompt is None:
            raise _Stop("match", "no clear winner and no model to ask")
        top = list(ranked[:5])
        before = next((f'{n.role} "{n.label}"' for n in old_nodes(old, old_pages)), "")
        scenario = find_scenario(outcome, self.state.plan)
        message = choice_message(
            old, top, before, "\n".join(scenario_lines(scenario)) if scenario else "", page_now
        )
        ref, reason, usage = pick_with_model(
            self.structured, self.system, message, {s.target.ref for s in top}, self.prompt
        )
        self.usage += usage
        if ref is None:
            raise _Stop("match", f"the model found no matching element: {reason}"[:MAX_ERROR_CHARS])
        chosen = next(s.target for s in top if s.target.ref == ref)
        return chosen, True, f"model: {reason}"


def make_self_healing_node(
    settings: EngineConfig,
    model: BaseChatModel | None = None,
    prompt: RenderedPrompt | None = None,
    *,
    run: Runner = run_playwright,
    gate: Gate = run_gate,
    run_repo: RepoRunner = run_repo_playwright,
    gate_repo: RepoGate = repo_gate,
) -> Node:
    """model=None: heal only clear winners (no model call ever). run_repo / gate_repo:
    the seams for --repo-tests runs (D90)."""
    structured = (
        for_structured_output(model).with_structured_output(ElementChoice, include_raw=True)
        if model is not None
        else None
    )
    system = SystemMessage(prompt.text) if prompt is not None else None

    def self_healing(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        if state.execution is None:
            raise SelfHealingError("self_healing ran without an execution result")
        suite: HealSuite = (
            TeamRepoSuite(settings, state, run_repo, gate_repo)
            if state.repo_suite is not None
            else GeneratedSuite(settings, state, run, gate)
        )
        healer = Healer(settings, state, suite, structured, system, prompt)
        failed = {o.test_id: o for o in state.execution.failed}
        todo = [
            d
            for d in state.diagnoses
            if d.may_heal(settings.heal_min_confidence) and d.test_id in failed
        ]
        patches: list[HealingPatch] = []
        assertions: list[AssertionPatch] = []
        failures: list[HealFailure] = []
        for d in todo[: settings.max_heals]:
            if d.assertion_fix is not None:
                try:
                    assertions.append(healer.heal_assertion(failed[d.test_id]))
                except _Stop as stop:
                    failures.append(
                        HealFailure(test_id=d.test_id, stage=stop.stage, reason=stop.reason)
                    )
                continue
            element = healer.element_of(failed[d.test_id])
            if element is not None and any(p.element == element for p in patches):
                # one patch per element: the re-run of that patch covered this test too
                reason = f"{element} is already healed by another patch"
                failures.append(HealFailure(test_id=d.test_id, stage="duplicate", reason=reason))
                continue
            try:
                patches.append(healer.heal(d, failed[d.test_id]))
            except _Stop as stop:
                failures.append(
                    HealFailure(test_id=d.test_id, stage=stop.stage, reason=stop.reason)
                )
        for d in todo[settings.max_heals :]:
            failures.append(
                HealFailure(test_id=d.test_id, stage="predicate", reason="over APP_MAX_HEALS")
            )
        detail = (
            f"healable={len(todo)} patched={len(patches)} assertions={len(assertions)} "
            f"failed={len(failures)} "
            f"model_calls={len(healer.usage)} "
            + " ".join(f"{f.test_id}:{f.stage}" for f in failures)
        ).strip()
        return {
            "patches": tuple(patches),
            "assertion_patches": tuple(assertions),
            "heal_failures": tuple(failures),
            "heal_rounds": state.heal_rounds + 1,
            "usage": healer.usage,
            "events": [NodeEvent(node=NODE, detail=detail)],
        }

    return self_healing


def apply_patches(
    pages: Sequence[GeneratedPage], patches: Sequence[HealingPatch]
) -> list[GeneratedPage]:
    """Each approved patch replaces ONE element's spec of the CURRENT page (two patches on
    one page both apply)."""
    out = list(pages)
    for patch in patches:
        page_name, _, element = patch.element.partition(".")
        i = next(
            (
                i
                for i, p in enumerate(out)
                if p.path == patch.page_path and p.model.name == page_name
            ),
            None,
        )
        if i is None:
            raise SelfHealingError(f"{patch.page_path} is not an approved page object")
        current = out[i]
        if next(e.locator for e in current.model.elements if e.name == element) != patch.old_spec:
            raise SelfHealingError(f"{patch.element} changed since the patch was made")
        out[i] = patched_page(current, element, patch.new_spec)
    return out


def apply_assertions(
    scripts: Sequence[GeneratedScript], patches: Sequence[AssertionPatch]
) -> list[GeneratedScript]:
    """Each approved patch replaces ONE spec by the copy that passed (D99)."""
    out = {s.path: s for s in scripts}
    for patch in patches:
        current = out.get(patch.spec_path)
        if current is None or current.code != patch.old_code:
            raise SelfHealingError(f"{patch.spec_path} changed since the patch was made")
        out[patch.spec_path] = current.model_copy(update={"code": patch.new_code})
    return list(out.values())


def apply_repo_patches(
    folder: Path, suite: RepoSuite, patches: Sequence[HealingPatch]
) -> RepoSuite:
    """Each approved patch rewrites ONE expression of the CURRENT page file in the copy (two
    patches on one file both apply); the manifest takes the new bytes, so run N+1 runs
    exactly what was approved (D30), and `healed` lists the files for the clone (D91)."""
    manifest = dict(suite.manifest)
    healed = list(suite.healed)
    for patch in patches:
        target = (folder / patch.page_path).resolve()
        if not target.is_relative_to(folder.resolve()) or patch.page_path not in manifest:
            raise SelfHealingError(f"{patch.page_path} is not a file of the approved copy")
        source = target.read_text(encoding="utf-8")
        element = next(
            (e for e in parse_page_file(patch.page_path, source) if e.qualified == patch.element),
            None,
        )
        if element is None or element.spec != patch.old_spec:
            raise SelfHealingError(f"{patch.element} changed since the patch was made")
        new_source = patch_source(source, element, patch.new_spec)
        try:
            check_repo_patch(patch.page_path, source, new_source, element, patch.new_spec)
        except RepoPatchError as exc:
            raise SelfHealingError(str(exc)) from exc
        target.write_text(new_source, encoding="utf-8")
        manifest[patch.page_path] = hashlib.sha256(new_source.encode("utf-8")).hexdigest()
        if patch.page_path not in healed:
            healed.append(patch.page_path)
    return suite.model_copy(update={"manifest": manifest, "healed": tuple(healed)})


def make_apply_heal_node(settings: EngineConfig) -> Node:
    """After a human approved: write the healed page objects + pages.json into the run
    folder; state.pages = the new approved bytes (Step 7's sha256 check runs exactly them)."""

    def apply_heal(state: WorkflowState) -> Update:
        if not (state.heal_approval and state.heal_approval.approved):
            raise SelfHealingError("apply_heal ran without an approval")
        names = [p.element for p in state.patches] + [p.spec_path for p in state.assertion_patches]
        detail = f"applied={len(names)} " + " ".join(names)
        event = [NodeEvent(node="apply_heal", detail=detail.strip())]
        if state.repo_suite is not None:  # D91: the copy only; the clone after its own gate
            suite = apply_repo_patches(
                repo_run_dir(settings, state.run_id), state.repo_suite, state.patches
            )
            return {"repo_suite": suite, "events": event}
        pages = apply_patches(state.pages, state.patches)
        scripts = apply_assertions(state.scripts, state.assertion_patches)
        write_scripts(run_dir(settings, state.run_id), scripts, pages)
        return {"pages": tuple(pages), "scripts": tuple(scripts), "events": event}

    return apply_heal
