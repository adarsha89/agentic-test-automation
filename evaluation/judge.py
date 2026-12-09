"""The DeepEval judge and the metrics, in one place (versions recorded in the CHANGELOG)."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepeval.metrics import GEval, PromptAlignmentMetric
from deepeval.metrics.base_metric import BaseMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from agentic_qa.config import Settings
from evaluation.conftest import JUDGE_MODEL

THRESHOLD = 0.7  # D56: every LLM-judged metric; below it the evaluation fails
RESULTS = Path(__file__).parent / "results"
_RECORDED: list[dict[str, Any]] = []


def measure(
    case_id: str,
    case: LLMTestCase,
    gated: list[BaseMetric],
    reported: list[BaseMetric] | None = None,
) -> list[str]:
    """Score every metric (none is skipped because another failed), record score + reason
    for the report, and return the GATED failures. The test asserts the list is empty.
    `reported` metrics are recorded only (D58: PromptAlignmentMetric judged by
    mistral-small:22b gave reasons that were wrong, 2026-12-08)."""
    failed: list[str] = []
    for metric in [*gated, *(reported or [])]:
        metric.measure(case)
        score = float(metric.score or 0.0)
        name = getattr(metric, "name", None) or type(metric).__name__
        _RECORDED.append(
            {
                "case": case_id,
                "metric": name,
                "score": round(score, 3),
                "gated": metric in gated,
                "reason": metric.reason,
            }
        )
        print(f"\n{case_id} {name}: {score:.2f} {metric.reason}")
        if score < THRESHOLD and metric in gated:
            failed.append(f"{name}={score:.2f}: {metric.reason}")
    return failed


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


def prompt_alignment(settings: Settings, instructions: tuple[str, ...]) -> PromptAlignmentMetric:
    """The registry's atomic rules (prompts/registry.py) are the instructions scored."""
    return PromptAlignmentMetric(
        prompt_instructions=list(instructions),
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )
