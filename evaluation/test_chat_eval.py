"""The support chat on the real indexes, with a local model and a local judge (D56, D57).

    uv run --group eval pytest -m eval evaluation/test_chat_eval.py -s

Deterministic: the right document was found, the answer holds the expected text, questions
without an answer are refused. Judged: faithfulness to the evidence. Needs both indexes built
(guide: docs/agentic-test-automation/ai-chat-support-guidance.md); a case whose source is
missing is skipped. Nothing leaves this machine.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model
from chat_support.answer import Reply, Turn, ask, evidence_text
from chat_support.sources import Source, open_all
from evaluation.judge import THRESHOLD, judge, measure

pytestmark = [pytest.mark.eval, pytest.mark.enable_socket]

GOLDEN: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "chat_golden.json").read_text(encoding="utf-8")
)
ANSWERABLE = [g for g in GOLDEN if g["sources"]]
UNANSWERABLE = [g for g in GOLDEN if not g["sources"]]
MIN_HIT_RATE = 0.9

_REPLIES: dict[str, Reply] = {}  # each question is answered once, then checked several ways


@pytest.fixture
def chat_settings() -> Settings:
    return Settings(
        llm_provider="ollama",
        chat_model="qwen2.5:14b-instruct",
        request_timeout_s=300,
        knowledge_sources_file=Path("knowledge_sources.example.yaml"),
        # as in .env.example: only names the index to open, nothing is cloned here
        automation_repo_url="https://github.com/adarsha89/sample-playwright-test-automation.git",
        automation_repo_commit="13237f8e83c7b34572c5177aef9ca87c182da055",
    )


def _built(case: dict[str, Any], sources: list[Source]) -> bool:
    """The index this case needs is there. CI has no automation repo index."""
    needed = "automation_repo" if any("/" in s for s in case["sources"]) else "shopflow_files"
    return needed in {s.name for s in sources if s.retriever}


def _reply(case: dict[str, Any], settings: Settings) -> Reply:
    if case["id"] not in _REPLIES:
        sources: list[Source] = open_all(settings)
        if not _built(case, sources):
            pytest.skip(f"index not built: {[s.problem for s in sources if s.problem]}")
        history = [Turn(q, a) for q, a in case.get("history", [])]
        model = get_chat_model(settings, "requirement")
        reply = ask(case["question"], history, sources, model)
        print(f"\n{case['id']}: [{reply.kind}] {reply.query}\n{reply.text}")
        _REPLIES[case["id"]] = reply
    return _REPLIES[case["id"]]


def _found(case: dict[str, Any], reply: Reply) -> bool:
    return any(e.chunk.source_id.split("#")[0] in case["sources"] for e in reply.evidence)


def test_the_right_document_is_found(chat_settings: Settings) -> None:
    sources = open_all(chat_settings)
    cases = [g for g in ANSWERABLE if _built(g, sources)]
    if not cases:
        pytest.skip("no index is built")
    misses = [g["id"] for g in cases if not _found(g, _reply(g, chat_settings))]
    rate = 1 - len(misses) / len(cases)
    print(f"\nhit rate {rate:.2f}, missed: {misses}")
    assert rate >= MIN_HIT_RATE


def _cases() -> list[Any]:
    """Known gaps stay visible in every report (xfail) without failing the run."""
    return [
        pytest.param(
            g,
            id=g["id"],
            marks=[pytest.mark.xfail(reason=g["known_gap"], strict=False)]
            if "known_gap" in g
            else [],
        )
        for g in ANSWERABLE
    ]


@pytest.mark.parametrize("case", _cases())
def test_the_answer_is_right_and_cited(case: dict[str, Any], chat_settings: Settings) -> None:
    reply = _reply(case, chat_settings)
    assert reply.kind == "answer"
    assert [t for t in case["contains"] if t.casefold() not in reply.text.casefold()] == []
    assert reply.cited
    assert reply.unknown == ()


@pytest.mark.parametrize("case", UNANSWERABLE, ids=lambda g: g["id"])
def test_a_question_without_an_answer_is_refused(
    case: dict[str, Any], chat_settings: Settings
) -> None:
    assert _reply(case, chat_settings).kind == "not_found"


def _cases() -> list[Any]:
    """Known gaps stay visible in every report (xfail) without failing the run."""
    return [
        pytest.param(
            g,
            id=g["id"],
            marks=[pytest.mark.xfail(reason=g["known_gap"], strict=False)]
            if "known_gap" in g
            else [],
        )
        for g in ANSWERABLE
    ]


def _judge(
    case_id: str,
    question: str,
    answer: str,
    cited: str,
    settings: Settings,
    *,
    control: bool = False,
) -> list[str]:
    """One judge call against the CITED passages. FaithfulnessMetric first extracts every claim
    of all 12 passages: each call hit DeepEval's 88 s limit on the local judge (2026-12-12)."""
    metric = GEval(
        name="Supported by its citations",
        evaluation_steps=[
            "Read the question in the input, the answer in the actual output, and the cited "
            "passages in the retrieval context.",
            "Check every fact in the answer is stated in the cited passages.",
            "Check the answer contradicts none of them. An answer that reports that the "
            "passages disagree, and they do, is correct.",
            "Do not lower the score because the answer is short or leaves out other facts.",
            "Give a high score only if every fact is supported and nothing is contradicted.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge(settings),
        threshold=THRESHOLD,
        async_mode=False,
    )
    test_case = LLMTestCase(input=question, actual_output=answer, retrieval_context=[cited])
    return measure(f"chat {case_id}", test_case, [metric], control=control)


@pytest.mark.parametrize("case", _cases())
def test_the_answer_is_faithful(case: dict[str, Any], chat_settings: Settings) -> None:
    reply = _reply(case, chat_settings)
    assert reply.used, "no cited answer to judge"
    cited = evidence_text(reply.used)
    assert _judge(case["id"], case["question"], reply.text, cited, chat_settings) == []


def test_the_judge_rejects_an_unsupported_answer(chat_settings: Settings) -> None:
    """A control: if this passes the judge, its other scores mean nothing."""
    question = "What tax rate does the checkout use?"
    cited = "[S1] shopflow_checkout_notes.txt\nTax = 8 % of the item total, rounded half up."
    wrong = "The tax rate is 19 % [S1]."
    assert _judge("control", question, wrong, cited, chat_settings, control=True) != []
