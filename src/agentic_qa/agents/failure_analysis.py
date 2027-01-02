"""Failure Analysis Agent: one evidence-grounded, code-guarded diagnosis per failed test.

For each failed test (at most APP_MAX_DIAGNOSES, D35):
1. code gathers the facts and the signal (analysis.facts, D33)
2. ONE structured call returns a DiagnosisDraft; a schema error or ungrounded evidence gets
   one retry (D36)
3. code applies the product-bug guard (D34), the drift fact (P8-1) and the role guard
   (analysis.guard)

The model never edits code, files a ticket, or decides alone whether a test is healed.
A sync node, like the Execution Agent: LangGraph runs it in a thread under ainvoke.
"""

import logging
from typing import Any, cast

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from ollama import ResponseError

from agentic_qa.agents.automation import scenario_lines
from agentic_qa.agents.execution import run_folder
from agentic_qa.agents.messages import block
from agentic_qa.analysis.facts import FailureFacts, build_facts
from agentic_qa.analysis.guard import (
    UNGROUNDED_MAX_CONFIDENCE,
    apply_guard,
    assertion_guard,
    data_guard,
    drift_guard,
    role_guard,
    story_guard,
    ungrounded,
)
from agentic_qa.automation_repo.suite import suite_files
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import Node, Update
from agentic_qa.healing.assertions import find_fix
from agentic_qa.integrations.db import users_of
from agentic_qa.llm import usage_from
from agentic_qa.snapshots.store import old_pages_for
from agentic_qa.state import (
    DiagnosisDraft,
    FailureDiagnosis,
    ModelUsage,
    NodeEvent,
    WorkflowState,
)

log = logging.getLogger(__name__)

NODE = "failure_analysis"
MAX_ERROR_CHARS = 1000  # of a schema error, in the retry message
Structured = Runnable[Any, Any]  # model.with_structured_output(..., include_raw=True)


class FailureAnalysisError(RuntimeError):
    """The node ran without an execution result (graph wiring is broken)."""


def facts_message(f: FailureFacts, clue: str | None = None) -> str:
    """Run data only (HumanMessage): the system prompt stays byte-identical and cached.
    The snapshots come first (D99): the model reads the pages before the code and the error."""
    o = f.outcome
    parts = [
        f"Test: {o.title or o.test_id}",
        f"Status: {o.status}",
        f"Signal: {f.signal}",
        f"Error location: {o.error_location or 'unknown'}",
    ]
    if f.missing_locator:
        parts.append(f"Locator that matched nothing: {f.missing_locator}")
        # NOT the matched_before fact: shown to qwen2.5 it turned test_data/product_bug
        # cases into "the app changed" (10/16, 2026-12-08). Code applies it (drift_guard).
    if clue:
        parts.append(f"Snapshot check: {clue}")
    parts.append(block("page_at_failure", f.page_at_failure or "(not available)"))
    if f.page_before:
        parts.append(block("page_before", f.page_before))
    if f.scenario is not None:
        parts.append(block("scenario", "\n".join(scenario_lines(f.scenario))))
    parts.append(block("spec", f.spec_code or "(not available)"))
    if f.page_objects:  # POM: the spec's locators live here
        parts.append(block("page_objects", f.page_objects))
    parts.append(block("error", o.error or "(no error message)"))
    return "\n\n".join(parts)


def _to_diagnosis(f: FailureFacts, draft: DiagnosisDraft, *, grounded: bool) -> FailureDiagnosis:
    cap = 1.0 if grounded else UNGROUNDED_MAX_CONFIDENCE
    return FailureDiagnosis(
        test_id=f.outcome.test_id,
        category=draft.category,
        root_cause=draft.root_cause,
        confidence=min(draft.confidence, cap),
        evidence=draft.evidence,
        suggested_fix=draft.suggested_fix,
        signal=f.signal,
        grounded=grounded,
    )


def diagnose(
    structured: Structured,
    system: SystemMessage,
    facts: FailureFacts,
    prompt: RenderedPrompt,
    clue: str | None = None,
) -> tuple[FailureDiagnosis | None, list[ModelUsage]]:
    """At most 2 model calls. None: no valid answer twice (no diagnosis: never healed)."""
    shown = facts_message(facts, clue)  # grounding = a quote from exactly this text (D36)
    messages: list[BaseMessage] = [system, HumanMessage(shown)]
    usage: list[ModelUsage] = []
    for attempt in (1, 2):
        try:
            out = cast(dict[str, Any], structured.invoke(messages))
        except ResponseError as exc:
            # Ollama stopped the answer ("token repeat limit reached"). One test without a
            # diagnosis must not end the run (SHOP-15, 2026-12-26): a person reviews it.
            log.warning("%s: the model call failed: %s", facts.outcome.test_id, exc)
            messages.append(HumanMessage("Your last answer was cut off. Answer again, shorter."))
            continue
        raw = cast(AIMessage, out["raw"])
        usage.append(usage_from(raw, node=NODE, prompt_version=prompt.version_id))
        draft = out["parsed"]
        if not isinstance(draft, DiagnosisDraft):
            error = str(out["parsing_error"])[:MAX_ERROR_CHARS]
            retry = f"Your answer did not match the schema: {error}\nAnswer again."
        elif bad := ungrounded(draft.evidence, shown):
            if attempt == 2:  # keep it, but it can never be trusted enough to heal
                return _to_diagnosis(facts, draft, grounded=False), usage
            quoted = "\n".join(f"- {line}" for line in bad)
            retry = (
                "These evidence lines are not exact quotes from the blocks:\n"
                f"{quoted}\nCopy evidence character for character from <error>, <spec>, "
                "<scenario>, <page_at_failure> or <page_before>. Answer again."
            )
        else:
            return _to_diagnosis(facts, draft, grounded=True), usage
        # Only a HumanMessage (not `raw`): a raw tool call would need a ToolMessage next.
        messages.append(HumanMessage(retry))
    return None, usage


def make_failure_analysis_node(
    model: BaseChatModel, prompt: RenderedPrompt, settings: EngineConfig
) -> Node:
    # Built once per run: the same SystemMessage for every failure -> stable, cacheable prefix.
    structured = model.with_structured_output(DiagnosisDraft, include_raw=True)
    system = SystemMessage(prompt.text)

    def failure_analysis(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        if state.execution is None:  # the router guarantees it; fail loudly if wiring breaks
            raise FailureAnalysisError("failure_analysis ran without an execution result")
        folder = run_folder(settings, state)
        repo_tests = {t.test_id: t for t in state.repo_suite.tests} if state.repo_suite else {}
        failed = state.execution.failed
        diagnoses: list[FailureDiagnosis] = []
        usage: list[ModelUsage] = []
        invalid = 0
        kinds = {sc.id: sc.kind for sc in state.plan.scenarios} if state.plan else {}
        for outcome in failed[: settings.max_diagnoses]:  # D35: bounded, one test at a time
            old_pages = old_pages_for(settings.snapshots_dir, state, outcome, folder)
            code = None
            if state.repo_suite is not None and outcome.test_id in repo_tests:  # D87
                code = suite_files(folder, repo_tests[outcome.test_id])
            facts = build_facts(
                outcome, folder, state.scripts, state.plan, state.pages, old_pages, code=code
            )
            scenario = "\n".join(scenario_lines(facts.scenario)) if facts.scenario else ""
            fix = find_fix(outcome, state.scripts, state.pages, facts.page_at_failure, scenario)
            clue = fix.proof if fix else None
            diagnosis, calls = diagnose(structured, system, facts, prompt, clue)
            usage += calls
            if diagnosis is None:
                invalid += 1
                continue
            # code has the last word (D34 + drift fact + role guard + data fact, Step 11c)
            guarded = role_guard(drift_guard(apply_guard(diagnosis), facts), facts)
            checked = data_guard(
                guarded,
                state.seed_facts,
                {
                    u
                    for sc in state.scripts
                    if outcome.test_id in sc.scenario_ids
                    for u in users_of(sc.code, settings.usernames)
                },
                kinds.get(outcome.test_id),
            )
            # the story's value against the app's: a product bug, never the test (SHOP-20)
            checked = story_guard(checked, facts, state.expectation_mismatches)
            diagnoses.append(
                assertion_guard(checked, fix.new if fix else None, fix.proof if fix else "")
            )
        detail = (
            f"failed={len(failed)} diagnosed={len(diagnoses)} "
            f"skipped={max(len(failed) - settings.max_diagnoses, 0)} invalid={invalid} "
            f"healable={sum(d.healable for d in diagnoses)} "
            f"guarded={sum(d.model_category is not None for d in diagnoses)} "
            f"blocked={sum(d.heal_blocked is not None for d in diagnoses)} "
            f"ungrounded={sum(not d.grounded for d in diagnoses)}"
        )
        return {
            "diagnoses": tuple(diagnoses),
            "usage": usage,
            "events": [NodeEvent(node=NODE, detail=detail)],
        }

    return failure_analysis
