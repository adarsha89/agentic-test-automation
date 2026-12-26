"""One explored test case -> one gated test on page objects, the test first (2026-12-25).

    START -> write_test -> map_pages -> check -> group_methods -> END
                 ^____________|___________|
                    what is wrong, at most max_write_attempts + max_repair_rounds answers

write_test:     the model writes a Playwright test on the plain `page`. Nothing about page objects.
map_pages:      code finds the page of every locator and makes the page objects from them; the
                test uses them as fixtures instead of `page` (automation/flat.py).
check:          the same gate as always, on the result. Its errors go back to the model with the
                lines of the test it wrote.
group_methods:  the model names neighbouring steps that belong together (login); code writes the
                methods and gates again. Optional: if anything about it fails, the test that passed
                is kept as it was.

The other writer (agents/automation.py) asks for page objects and test in one answer, and the two
have to fit. Here they can't disagree: one is made from the other. Nothing is run before a person
approved it (D30): the gate only type-checks, lints and lists.

Same contract as make_automation_node(explored_before=True), so the writing subgraph
(agents/write_orchestrator_worker.py) runs either one as its worker (EngineConfig.uses_flat_tests).
"""

import asyncio
import dataclasses
import logging
import re
from collections.abc import Hashable, Sequence
from typing import Any, TypedDict

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from ollama import ResponseError

from agentic_qa.agents.automation import (
    MAX_ERROR_CHARS,
    MAX_LAST_ERROR_CHARS,
    NOTHING_CHANGED,
    AutomationAgentError,
    Gate,
    _text,
    case_text,
    change_request_message,
    fixed_codes,
    gate_error_text,
    latest_per_page,
    page_states,
    plan_message,
    refusal_text,
    refuse_typed_passwords,
    states_in_prompt,
    states_message,
    users_block,
    without_origin,
    write_message,
)
from agentic_qa.agents.messages import block
from agentic_qa.automation.checks import observed_checks
from agentic_qa.automation.exploration import load_snapshots
from agentic_qa.automation.flat import (
    Converted,
    Method,
    Seen,
    Statement,
    added_ending,
    runs,
    to_flat,
    to_page_objects,
    with_methods,
    worked_locators,
)
from agentic_qa.automation.gate import GateProblem, GateResult
from agentic_qa.automation.locators import LOCATORS_FILE, load_locators, locator_lines
from agentic_qa.automation.logins import needs_login, typed_password_fields
from agentic_qa.automation.page_path import seen_app
from agentic_qa.automation.pages import to_generated
from agentic_qa.automation.tags import story_tag
from agentic_qa.automation.writer import (
    discard,
    keep_failed,
    run_dir,
    write_scripts,
    write_snapshots,
)
from agentic_qa.automation_repo.render import change_plan_block
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import AsyncNode, Update
from agentic_qa.knowledge import NO_RETRIEVER, Retriever, knowledge_message, plan_query, retrieve
from agentic_qa.llm import for_writing, usage_from, warmer
from agentic_qa.state import (
    ExpectationMismatch,
    GeneratedPage,
    GeneratedScript,
    ModelUsage,
    NodeEvent,
    PageModel,
    WorkflowState,
)

log = logging.getLogger(__name__)

USAGE_NODE = "automation_write"  # the report's cost of writing, whichever writer ran
MAX_TEST_CHARS = 8000  # state.ScriptDraft.code
MAX_MISMATCHES = 20
_FENCE = re.compile(r"```[a-zA-Z]*[ \t]*\n(.*?)(?:\n[ \t]*```|\Z)", re.DOTALL)
_MISMATCH = re.compile(
    r"^\W*MISMATCH\W+expected:\s*(.+?)\s*\|\s*observed:\s*(.+?)\s*$", re.MULTILINE
)
_METHOD = re.compile(r"^\W*(\d+)\s*(?:-|–|to)\s*(\d+)\W+([a-z][A-Za-z0-9]{0,39})\b", re.MULTILINE)


def code_in(answer: str) -> tuple[str, str]:
    """(the test's code, why there is none). The longest block: a small model may quote another."""
    found = [m for m in _FENCE.finditer(answer) if "test(" in m[1]]
    if not found:
        return "", "your answer has no ```ts block with the test"
    best = max(found, key=lambda m: len(m[1]))
    if not best[0].rstrip().endswith("```"):
        return "", "your answer was cut off before the test ended: write a shorter one"
    if len(best[1]) > MAX_TEST_CHARS:
        return "", f"the test is longer than {MAX_TEST_CHARS} characters: write a shorter one"
    return best[1].strip() + "\n", ""


def mismatches_in(answer: str, scenario_id: str) -> tuple[ExpectationMismatch, ...]:
    """The MISMATCH lines after the block, each expected value once."""
    seen: dict[str, ExpectationMismatch] = {}
    for m in _MISMATCH.finditer(_FENCE.sub("", answer)):
        given = ExpectationMismatch(
            scenario_id=scenario_id, expected=m[1][:300], observed=m[2][:300]
        )
        seen.setdefault(given.expected, given)
    return tuple(seen.values())[:MAX_MISMATCHES]


def methods_in(answer: str) -> list[Method]:
    return [Method(int(m[1]), int(m[2]), m[3]) for m in _METHOD.finditer(answer)]


def steps_message(groups: Sequence[Sequence[Statement]], change_plan: str = "") -> str:
    lines: list[str] = []
    for n, group in enumerate(groups, start=1):
        lines += [f"Group {n}, {group[0].page}:", *(f"{s.number}. {s.text}" for s in group)]
    steps = block("steps", "\n".join(lines))
    return f"{change_plan}\n\n{steps}" if change_plan else steps


def correction_message(answer: str, error: str) -> str:
    return (
        f"{block('previous_answer', answer[:MAX_TEST_CHARS])}\n\n"
        f"Your test did not pass the checks:\n{error[:MAX_ERROR_CHARS]}\n\n"
        "Answer again with the whole corrected test in one ```ts block. Keep every step and check "
        "that was right."
    )


def errors_of(result: GateResult, script: GeneratedScript, test: Converted, flat: str) -> str:
    """The gate's errors in the lines of the test the model wrote, not of the one code made."""
    own = tuple(
        dataclasses.replace(p, line=test.flat_line(p.line)) if p.file == script.path else p
        for p in result.problems
    )
    text = "\n".join(
        f"{f'line {p.line}: ' if p.line else ''}{p.message} {p.rule}".rstrip() for p in own
    )
    shown = dataclasses.replace(result, errors=text or result.errors, problems=own)
    return gate_error_text(shown, {script.path: flat})


class FlatState(TypedDict):
    answers: int  # asked so far
    answer: str  # the model's last one, as text
    flat: str  # the test in it; "" when it has none
    error: str  # why it can't be used; "" when it can
    converted: Converted | None
    script: GeneratedScript | None  # passed the gate
    pages: tuple[PageModel, ...]
    methods: list[str]


def build_flat_graph(
    write_test: Any, map_pages: Any, check: Any, group_methods: Any, *, max_answers: int
) -> CompiledStateGraph[FlatState, None, FlatState, FlatState]:
    def again_or(state: FlatState, then: str) -> str:
        if not state["error"]:
            return then
        return "write_test" if state["answers"] < max_answers else "failed"

    def after_map(state: FlatState) -> str:
        return again_or(state, "check")

    def after_check(state: FlatState) -> str:
        return again_or(state, "group_methods")

    graph = StateGraph(FlatState)
    graph.add_node("write_test", write_test)
    graph.add_node("map_pages", map_pages)
    graph.add_node("check", check)
    graph.add_node("group_methods", group_methods)
    graph.add_edge(START, "write_test")
    graph.add_edge("write_test", "map_pages")
    ends: dict[Hashable, str] = {"write_test": "write_test", "failed": END}
    graph.add_conditional_edges("map_pages", after_map, {**ends, "check": "check"})
    graph.add_conditional_edges("check", after_check, {**ends, "group_methods": "group_methods"})
    graph.add_edge("group_methods", END)
    return graph.compile(checkpointer=False)  # nothing here pauses for a person


def make_flat_writer_node(
    model: BaseChatModel,
    test_prompt: RenderedPrompt,
    methods_prompt: RenderedPrompt,
    *,
    settings: EngineConfig,
    gate: Gate,
    retriever: Retriever = NO_RETRIEVER,
    ollama: bool = False,
) -> AsyncNode:
    """Writes the test of the ONE scenario in the state's plan, from its run folder."""
    writer = for_writing(model, settings)
    again = warmer(writer) if ollama else writer
    max_answers = settings.max_write_attempts + settings.max_repair_rounds

    async def flat_writer(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.plan
        if plan is None or len(plan.scenarios) != 1:
            raise AutomationAgentError("the flat writer writes one scenario at a time")
        (scenario,) = plan.scenarios
        folder = run_dir(settings, state.run_id)
        origin = settings.target_origin
        snapshots = [without_origin(s, origin) for s in load_snapshots(folder)]  # oldest first
        if not snapshots:
            raise AutomationAgentError(
                f"exploration of {settings.target_base_url} left no page snapshot"
            )
        newest_first = snapshots[::-1]
        stored = load_locators(folder / LOCATORS_FILE)
        cases = [without_origin(case_text(c), origin) for c in state.test_cases]
        seen = Seen(
            newest_first,
            seen_app(snapshots, state.tool_calls),
            worked_locators(stored),
            "\n".join([plan_message(plan), *cases]),
        )
        usage: list[ModelUsage] = []
        attempts: list[dict[str, Any]] = []  # kept for diagnosis if every answer fails
        stages: list[str] = []

        chunks, found = await asyncio.to_thread(  # sync search: not on the event loop
            retrieve,
            retriever,
            plan_query(plan),
            k=settings.knowledge_top_k,
            limit=settings.knowledge_max_chunks,
        )
        states = page_states(snapshots)
        shown = [states[i] for i in sorted(states_in_prompt(states))]
        prompt = write_message(
            plan,
            (),
            knowledge_message(chunks),
            observed_checks(state.tool_calls),
            (),
            locator_lines(folder / LOCATORS_FILE, snapshots=newest_first, code_only=True),
            cases,
            states_message(shown, set(range(len(shown)))),
        )
        if users := users_block(settings, for_code=True):
            prompt += f"\n\n{users}"
        revision = len(state.script_change_requests)
        if revision:  # the reviewer saw page objects; the model gets the test without them
            models = [p.model for p in state.pages]
            before = [s.model_copy(update={"code": to_flat(s.code, models)}) for s in state.scripts]
            prompt += "\n\n" + change_request_message(before, (), state.script_change_requests)

        async def ask(
            llm: BaseChatModel, version: RenderedPrompt, messages: Sequence[BaseMessage]
        ) -> AIMessage:
            raw = await llm.ainvoke([SystemMessage(version.text), *messages])
            usage.append(usage_from(raw, node=USAGE_NODE, prompt_version=version.version_id))
            return raw

        def refused(stage: str, error: str, answer: str) -> dict[str, Any]:
            stages.append(stage)
            log.warning("%s: refused (%s): %s", state.run_id, stage, error[:MAX_LAST_ERROR_CHARS])
            attempts.append({"stage": stage, "error": error, "answer": answer})
            return {"error": error}

        async def gated(
            code: str, pages: Sequence[PageModel]
        ) -> tuple[GateResult, GeneratedScript, list[GeneratedPage]]:
            script = GeneratedScript(
                path=f"{scenario.id.lower()}.spec.ts",
                scenario_ids=(scenario.id,),
                code=code,
                tag=story_tag(plan.story_id),
            )
            made = to_generated(pages)
            write_scripts(folder, [script], made)
            # subprocesses block: run the gate in a thread, not on the event loop
            result = await asyncio.to_thread(gate, folder, [script], settings)
            fixed = fixed_codes([script], result.fixed)
            script = script.model_copy(update={"code": fixed.get(scenario.id, script.code)})
            return result, script, made

        async def write_test(now: FlatState) -> dict[str, Any]:
            messages: list[BaseMessage] = [HumanMessage(prompt)]
            if now["error"]:
                messages.append(HumanMessage(correction_message(now["answer"], now["error"])))
            asked = {"answers": now["answers"] + 1, "error": ""}
            try:
                raw = await ask(again if now["error"] else writer, test_prompt, messages)
            except ResponseError as exc:  # Ollama stopped it: "token repeat limit reached"
                why = f"the model call failed: {exc}"
                return asked | {"flat": "", "answer": ""} | refused("model", why, "")
            answer = _text(raw.content)
            flat, why = code_in(answer)
            if not why and flat == now["flat"]:
                why = f"{NOTHING_CHANGED}\n{now['error']}"
            if why:
                log.warning("%s: %s", state.run_id, refusal_text("answer", raw, why))
                return asked | {"flat": flat, "answer": answer} | refused("answer", why, answer)
            return asked | {"flat": flat, "answer": answer}

        def map_pages(now: FlatState) -> dict[str, Any]:
            if now["error"]:  # there is no test to read
                return {}
            converted = to_page_objects(now["flat"], seen)
            steps = [step for c in state.test_cases for step in c.steps]
            asked = state.script_change_requests
            if ending := added_ending(now["flat"], steps, scenario.expected, asked):
                converted = dataclasses.replace(converted, problems=(*converted.problems, ending))
            if converted.problems:
                lines = now["flat"].splitlines()
                error = "\n".join(
                    f"line {n}: {why}\n  {lines[n - 1].strip()}" for n, why in converted.problems
                )
                return refused("pages", error, now["answer"])
            return {"converted": converted}

        async def check(now: FlatState) -> dict[str, Any]:
            converted = now["converted"]
            assert converted is not None  # noqa: S101  (map_pages: no error, so a test)
            result, script, _ = await gated(converted.code, converted.pages)
            result = refuse_password_fields(result, script, converted.pages)
            if not result.ok:
                error = errors_of(result, script, converted, now["flat"])
                return refused(result.stage, error, now["answer"])
            stages.append("passed")
            return {"script": script, "pages": converted.pages}

        def refuse_password_fields(
            result: GateResult, script: GeneratedScript, pages: Sequence[PageModel]
        ) -> GateResult:
            """automation.refuse_typed_passwords, for a test that fills the field itself."""
            external = settings.target_kind == "external"
            if (external and not settings.target_users) or not needs_login(scenario):
                return result
            instead = "credentials.<name>.password" if external else "demoPassword"
            made_up = tuple(
                GateProblem(
                    script.path,
                    f"this password does not exist: use the fixture, .fill({instead})",
                    line,
                    "checks",
                )
                for line, _ in typed_password_fields(script.code, pages)
            )
            if not made_up:
                return result
            return dataclasses.replace(
                result,
                ok=False,
                stage="checks" if result.ok else result.stage,
                problems=(*made_up, *result.problems),
            )

        async def group_methods(now: FlatState) -> dict[str, Any]:
            script, pages = now["script"], now["pages"]
            assert script is not None  # noqa: S101  (check: passed)
            groups = runs(script.code, pages)
            if not groups:
                return {}
            approval = state.change_plan_approval
            approved = approval is not None and approval.approved
            team = change_plan_block(state.change_plan) if state.change_plan and approved else ""
            try:
                message = HumanMessage(steps_message(groups, team))
                raw = await ask(writer, methods_prompt, [message])
                named = methods_in(_text(raw.content))
                code, models, kept = with_methods(script.code, pages, named)
                if not kept:
                    return {}
                result, better, made = await gated(code, models)
                result = refuse_typed_passwords(result, [better], made, plan, settings)
                if result.ok:
                    return {"script": better, "pages": models, "methods": kept}
                why = result.errors
            except Exception as exc:  # a nicety must not cost a test that passed
                why = str(exc) or type(exc).__name__
            log.warning("%s: kept without methods: %s", state.run_id, why[:MAX_LAST_ERROR_CHARS])
            write_scripts(folder, [script], to_generated(pages))
            return {}

        start = FlatState(
            answers=0, answer="", flat="", error="", converted=None, script=None, pages=(),
            methods=[],
        )  # fmt: skip
        graph = build_flat_graph(
            write_test, map_pages, check, group_methods, max_answers=max_answers
        )
        final = await graph.ainvoke(start, {"recursion_limit": 3 * max_answers + 5})
        script: GeneratedScript | None = final["script"]
        if script is None:
            discard(folder)  # never leave code that failed the gate on disk
            kept_at = keep_failed(settings, state.run_id, prompt, attempts)
            raise AutomationAgentError(
                f"no gated script for {scenario.id} after {final['answers']} answers "
                f"(gate: {','.join(stages)}): {final['error'][:MAX_LAST_ERROR_CHARS]}"
                f" (sent and answered: {kept_at})",
                usage=usage,
            )
        write_snapshots(folder, latest_per_page(snapshots))  # D45: what it was written from
        mismatches = mismatches_in(final["answer"], scenario.id)
        methods: list[str] = final["methods"]
        detail = (
            f"flat answers={final['answers']} scripts=1 page_objects={len(final['pages'])} "
            f"states={len(shown)}"
            + (f" methods={','.join(methods)}" if methods else "")
            + (f" revision={revision}" if revision else "")
            + (f" mismatches={scenario.id}" if mismatches else "")
            + f" gate={','.join(stages)}{found}"
        )
        return {
            "scripts": (script,),
            "pages": tuple(to_generated(final["pages"])),
            "expectation_mismatches": mismatches,
            "tool_calls": [],  # exploring made them, and has them in the state
            "usage": usage,
            "events": [NodeEvent(node="automation", detail=detail)],
        }

    return flat_writer
