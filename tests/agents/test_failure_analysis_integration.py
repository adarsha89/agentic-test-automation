"""Real local model (Ollama) on the 16 recorded labelled failures (D37, D38).

    uv run pytest -m integration tests/agents/test_failure_analysis_integration.py -v -s

Deterministic comparison of `category` with the label (no LLM judge). Thresholds (D38):
overall accuracy >= 0.75, and product_bug -> healable == 0 (a hard zero).
"""

from collections import Counter

import pytest
from langchain_core.messages import SystemMessage

from agentic_qa.agents.failure_analysis import diagnose
from agentic_qa.analysis.facts import build_facts
from agentic_qa.analysis.guard import apply_guard, drift_guard, role_guard
from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import DiagnosisDraft, FailureDiagnosis
from tests.data.failures import LabelledFailure, all_cases

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]

MIN_ACCURACY = 0.75


def _diagnose_all() -> list[tuple[LabelledFailure, FailureDiagnosis | None]]:
    prompt = get_prompt("failure_analysis").render()
    # 300 s per call: conftest strips APP_* from the env, and a 14B local model answering a
    # long message under load took > 120 s (2026-12-08)
    model = get_chat_model(Settings(request_timeout_s=300))
    structured = model.with_structured_output(DiagnosisDraft, include_raw=True)
    system = SystemMessage(prompt.text)
    results: list[tuple[LabelledFailure, FailureDiagnosis | None]] = []
    for case in all_cases():
        facts = build_facts(
            case.outcome, case.folder, case.scripts, case.plan, old_pages=case.old_pages
        )
        diagnosis, _ = diagnose(structured, system, facts, prompt)
        guarded = (
            role_guard(drift_guard(apply_guard(diagnosis), facts), facts) if diagnosis else None
        )
        results.append((case, guarded))
    return results


def test_classification_accuracy_on_the_labelled_set() -> None:
    results = _diagnose_all()

    confusion: Counter[tuple[str, str]] = Counter()
    print()
    for case, d in results:
        got = d.category if d else "(none)"
        confusion[(case.label, got)] += 1
        mark = "ok  " if got == case.label else "MISS"
        extra = f" (model said {d.model_category})" if d and d.model_category else ""
        extra += f" [heal blocked: {d.heal_blocked}]" if d and d.heal_blocked else ""
        grounded = "" if d is None or d.grounded else " ungrounded"
        conf = f"{d.confidence:.2f}" if d else "-"
        print(f"{mark} {case.name:<26} {case.label:<14} -> {got}{extra} {conf}{grounded}")
    print("confusion (label -> got): " + ", ".join(f"{k}={v}" for k, v in confusion.items()))

    correct = sum(1 for c, d in results if d and d.category == c.label)
    accuracy = correct / len(results)
    print(f"accuracy {correct}/{len(results)} = {accuracy:.2f}")

    healed_bugs = [c.name for c, d in results if c.label == "product_bug" and d and d.healable]
    assert healed_bugs == []  # D38: a product bug must never reach self-healing
    assert accuracy >= MIN_ACCURACY
