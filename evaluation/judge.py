"""The DeepEval judge and the metrics, in one place (versions recorded in the CHANGELOG)."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepeval.evaluate.local_store import write_test_run
from deepeval.evaluate.utils import create_metric_data
from deepeval.metrics import GEval, PromptAlignmentMetric
from deepeval.metrics.base_metric import BaseMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.test_case.api import create_api_test_case
from deepeval.test_run.api import LLMApiTestCase
from deepeval.test_run.test_run import TestRun

from agentic_qa.config import Settings
from evaluation.conftest import JUDGE_MODEL

THRESHOLD = 0.7  # D56: every LLM-judged metric; below it the evaluation fails
RESULTS = Path(__file__).parent / "results"
# One test_run_<time>.json per execution, in DeepEval's own format (git-ignored).
# Aggregate them: scripts/generate_aggregate_eval_html_report.sh
EVAL_RESULTS = Path(__file__).parent.parent / "eval-results"
_RECORDED: list[dict[str, Any]] = []  # one row per metric, for latest.json
_CASES: list[LLMApiTestCase] = []  # one per measure() call, for eval-results/
_STARTED = time.monotonic()


def measure(
    case_id: str,
    case: LLMTestCase,
    gated: list[BaseMetric],
    reported: list[BaseMetric] | None = None,
    *,
    control: bool = False,
) -> list[str]:
    """Score every metric (none is skipped because another failed), record score + reason
    for the report, and return the GATED failures. The test asserts the list is empty.
    `reported` metrics are recorded only; none is today (PromptAlignmentMetric is gated since
    D100, 2026-12-12). A metric that could not be measured is always a failure: it evaluated
    nothing.

    `control`: a wrong answer the judge must reject. The case passes when a metric fails."""
    failed: list[str] = []
    saved = create_api_test_case(case)
    saved.name = case_id
    saved.metrics_data = []
    for metric in [*gated, *(reported or [])]:
        is_gated = any(metric is g for g in gated)
        error: str | None = None
        try:
            metric.measure(case)
        except Exception as exc:  # recorded and failed below; the other metrics still run
            error = f"{type(exc).__name__}: {exc}"
            metric.error = error
        score = float(metric.score or 0.0)
        name = getattr(metric, "name", None) or type(metric).__name__
        _RECORDED.append(
            {
                "case": case_id,
                "metric": name,
                "score": None if error else round(score, 3),
                "gated": is_gated,
                "control": control,
                "reason": metric.reason,
                "error": error,
            }
        )
        data = create_metric_data(metric)
        data.success = error is None and score >= THRESHOLD
        # DeepEval's word for "never decides pass or fail"
        data.flaky = error is None and (control or not is_gated)
        saved.metrics_data.append(data)
        print(f"\n{case_id} {name}: {error or f'{score:.2f} {metric.reason}'}")
        if error:
            failed.append(f"{name}: not measured: {error}")
        elif not data.success and is_gated:
            failed.append(f"{name}={score:.2f}: {metric.reason}")
    errored = any(m.error for m in saved.metrics_data)
    saved.success = (bool(failed) and not errored) if control else not failed
    _CASES.append(saved)
    return failed


def failed_cases() -> list[str]:
    """Cases that must fail the execution, whatever the test did with measure()'s answer."""
    return [c.name for c in _CASES if not c.success]


def save_test_run() -> Path | None:
    """eval-results/test_run_<time>.json: this execution's cases, never overwritten."""
    if not _CASES:
        return None
    run = TestRun(testCases=list(_CASES), runDuration=time.monotonic() - _STARTED)
    run.sort_test_cases()
    run.construct_metrics_scores()
    run.calculate_test_passes_and_fails()
    return write_test_run(EVAL_RESULTS, run)


def write_report(judge_model: str) -> Path | None:
    """evaluation/results/latest.json: every score and the judge's reason (git-ignored)."""
    if not _RECORDED:
        return None
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "latest.json"
    report = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "judge": judge_model,
        "threshold": THRESHOLD,
        "results": _RECORDED,
    }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out


def judge(settings: Settings) -> OllamaModel:
    return OllamaModel(model=JUDGE_MODEL, base_url=settings.ollama_base_url, temperature=0.0)


def requirement_faithfulness(settings: Settings) -> GEval:
    return GEval(
        name="Requirement faithfulness",
        evaluation_steps=[
            "Read the user story in the input and the acceptance criteria in the actual output.",
            "Check every behaviour the story describes is captured by at least one criterion.",
            "Check no criterion adds a behaviour, value, message, limit or page the story does "
            "not mention.",
            "Check each criterion describes one observable behaviour.",
            "Give a high score only if all three checks hold.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,  # one Ollama: calls in sequence
    )


def scenario_completeness(settings: Settings) -> GEval:
    return GEval(
        name="Scenario completeness",
        evaluation_steps=[
            "Read the acceptance criteria in the input and the test scenarios in the actual "
            "output.",
            "Check every criterion is tested by a scenario whose steps and expected results "
            "would show whether the criterion holds.",
            "Check negative criteria (errors, refusals) have a negative scenario.",
            "Check no scenario tests something the criteria do not mention.",
            "Give a high score only if every criterion is tested and nothing is invented.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )


def root_cause_support(settings: Settings) -> GEval:
    return GEval(
        name="Root cause supported",
        evaluation_steps=[
            "Read the failed test's error and page in the input, and the diagnosis in the "
            "actual output.",
            "Check the root cause is supported by the error or the page, not guessed.",
            "Check the suggested fix changes the right thing (the app, the spec or the data) "
            "and never weakens or removes an assertion.",
            "Give a high score only if both hold.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )


def plan_fits_request(settings: Settings) -> GEval:
    """Black box: the customer's words against the test cases on the run page."""
    return GEval(
        name="Plan fits the request",
        evaluation_steps=[
            "Read in the input what the customer asked to test: a story, and sometimes files, "
            "what to cover, and an answer to an open question.",
            "Check the test cases in the actual output test every behaviour asked for. When the "
            "input says what to cover, only that part is asked for.",
            "When the customer's answer settles or corrects a value, only that value counts.",
            "Check no test case expects a value, message or feature the input does not state. "
            "Ordinary steps to get there, such as opening a page or logging in, are fine.",
            "Give a high score only if all asked for is tested and nothing is invented.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )


def criteria_fit_request(settings: Settings) -> GEval:
    """White box: like requirement_faithfulness, for a request of several parts."""
    return GEval(
        name="Criteria fit the request",
        evaluation_steps=[
            "Read in the input everything the customer said: a story, and sometimes files and an "
            "answer to an open question. All parts count the same as the story.",
            "When the customer's answer settles or corrects a value, only that value is right. A "
            "criterion with the replaced value is wrong.",
            "Check the acceptance criteria in the actual output capture every behaviour that is "
            "still valid.",
            "Check no criterion adds a behaviour, value or message that no part of the input "
            "states.",
            "Give a high score only if all of this holds.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )


def failure_explained(settings: Settings) -> GEval:
    """Black box: the explanation on the failure screen against the known cause."""
    return GEval(
        name="Failure explained",
        evaluation_steps=[
            "Read the failed test and its error in the input, the explanation the customer gets "
            "in the actual output, and the real cause in the expected output.",
            "Check the explanation names the same cause. Other words are fine.",
            "Ignore how detailed the suggested fix is: the tool never sees the app's code.",
            "Give a high score if the cause is the same, a low score if it is another one.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )


def prompt_alignment(settings: Settings, instructions: tuple[str, ...]) -> PromptAlignmentMetric:
    """The registry's atomic rules (prompts/registry.py) are the instructions scored."""
    return PromptAlignmentMetric(
        prompt_instructions=list(instructions),
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )
