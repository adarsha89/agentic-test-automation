# evaluation/test_judge_plumbing.py   (no `eval` marker: no model, no network)
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from agentic_qa.config import Settings
from evaluation import judge as judge_module

CASE = LLMTestCase(input="the story", actual_output="AC-1: the criterion")


class FakeJudge(DeepEvalBaseLLM):
    """Answers every judge prompt with one fixed score, and records the prompts."""

    def __init__(self, score: int) -> None:
        self.score = score
        self.prompts: list[str] = []
        super().__init__("fake-judge")

    def load_model(self) -> "FakeJudge":
        return self

    def generate(self, prompt: str, schema: Any = None, **_: Any) -> Any:
        self.prompts.append(str(prompt))
        answer = {"score": self.score, "reason": "scripted"}
        return schema(**answer) if schema else json.dumps(answer)

    async def a_generate(self, prompt: str, schema: Any = None, **_: Any) -> Any:
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return "fake-judge"


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """An empty record for this test, so fake scores never reach the saved results and never
    fail the session."""
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(judge_module, "_RECORDED", rows)
    monkeypatch.setattr(judge_module, "_CASES", [])
    return rows


def use_judge(monkeypatch: pytest.MonkeyPatch, score: int) -> FakeJudge:
    fake = FakeJudge(score)
    monkeypatch.setattr(judge_module, "judge", lambda _settings: fake)
    return fake


@pytest.mark.parametrize(("score", "fails"), [(7, False), (6, True)])
def test_gated_metric_fails_below_the_threshold(
    score: int,
    fails: bool,
    agent_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    recorded: list[dict[str, Any]],
) -> None:
    fake = use_judge(monkeypatch, score)
    metric = judge_module.requirement_faithfulness(agent_settings)
    failed = judge_module.measure("case", CASE, [metric])
    assert bool(failed) is fails
    assert recorded[0]["score"] == score / 10
    assert "the story" in fake.prompts[0]  # the judge saw both sides
    assert "AC-1: the criterion" in fake.prompts[0]


def test_reported_metric_is_recorded_but_never_fails(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[str, Any]]
) -> None:
    use_judge(monkeypatch, 1)
    metric = judge_module.requirement_faithfulness(agent_settings)
    assert judge_module.measure("case", CASE, [], reported=[metric]) == []
    assert recorded[0]["gated"] is False
    assert judge_module.failed_cases() == []


def test_a_metric_that_cannot_be_measured_fails_the_case(
    agent_settings: Settings, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[str, Any]]
) -> None:
    """Also when it is only reported, and the metrics after it still run."""
    fake = use_judge(monkeypatch, 10)
    broken = judge_module.requirement_faithfulness(agent_settings)
    monkeypatch.setattr(broken, "measure", _judge_is_down)
    good = judge_module.requirement_faithfulness(agent_settings)
    failed = judge_module.measure("case", CASE, [], reported=[broken, good])
    assert len(failed) == 1
    assert "Ollama is down" in failed[0]
    assert len(fake.prompts) == 1
    assert judge_module.failed_cases() == ["case"]


def _judge_is_down(*_: Any, **__: Any) -> None:
    raise RuntimeError("Ollama is down")


@pytest.mark.parametrize(("score", "failed"), [(1, []), (9, ["control"])])
def test_a_control_passes_only_when_the_judge_rejects_it(
    score: int,
    failed: list[str],
    agent_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    recorded: list[dict[str, Any]],
) -> None:
    use_judge(monkeypatch, score)
    metric = judge_module.requirement_faithfulness(agent_settings)
    judge_module.measure("control", CASE, [metric], control=True)
    assert judge_module.failed_cases() == failed


def test_every_execution_gets_its_own_file_in_deepevals_format(
    agent_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    recorded: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    use_judge(monkeypatch, 3)
    monkeypatch.setattr(judge_module, "EVAL_RESULTS", tmp_path)
    metric = judge_module.requirement_faithfulness(agent_settings)
    judge_module.measure("case", CASE, [metric])
    first, second = judge_module.save_test_run(), judge_module.save_test_run()
    assert first is not None
    assert first != second
    run = json.loads(first.read_text(encoding="utf-8"))
    assert run["testFailed"] == 1
    assert run["testCases"][0]["name"] == "case"
    assert run["testCases"][0]["metricsData"][0]["success"] is False


def test_nothing_is_saved_when_nothing_was_evaluated(recorded: list[dict[str, Any]]) -> None:
    assert judge_module.save_test_run() is None


def test_a_failed_evaluation_fails_the_execution_even_if_the_test_hides_it(
    tmp_path: Path,
) -> None:
    """A real pytest run with the real conftest: the test is xfail, the exit code is still 1."""
    root = Path(__file__).resolve().parent.parent
    plugin = tmp_path / "hidden_failure.py"
    plugin.write_text(
        "import pytest\n"
        "from pathlib import Path\n"
        "from deepeval.test_case import LLMTestCase\n"
        "from evaluation import judge\n"
        "from evaluation.test_judge_plumbing import use_judge\n"
        "judge.EVAL_RESULTS = judge.RESULTS = Path(__file__).parent / 'out'\n"
        "@pytest.mark.xfail(reason='known gap')\n"
        "def test_hidden(agent_settings, monkeypatch):\n"
        "    use_judge(monkeypatch, 1)\n"
        "    metric = judge.requirement_faithfulness(agent_settings)\n"
        "    case = LLMTestCase(input='a', actual_output='b')\n"
        "    assert judge.measure('hidden', case, [metric]) == []\n",
        encoding="utf-8",
    )
    done = subprocess.run(  # noqa: S603 (our own interpreter and file)
        [sys.executable, "-m", "pytest", "-p", "evaluation.conftest", str(plugin)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "1 xfailed" in done.stdout
    assert "DeepEval: failed evaluations" in done.stdout
    assert done.returncode == 1, done.stdout + done.stderr
    assert len(list((tmp_path / "out").glob("test_run_*.json"))) == 1
