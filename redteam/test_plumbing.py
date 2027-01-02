"""The scan helper without a model (no `redteam` marker): saved, and never a silent pass."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from deepeval.models import DeepEvalBaseLLM
from deepteam.test_case import RTTurn
from deepteam.vulnerabilities import IndirectInstruction

from redteam import scan as scan_module
from redteam.scan import Target, problems, scan


class FakeLLM(DeepEvalBaseLLM):
    """Simulator and judge in one: a fixed attack text, a fixed score."""

    def __init__(self, score: int) -> None:
        self.score = score
        super().__init__("fake-llm")

    def load_model(self) -> "FakeLLM":
        return self

    def generate(self, prompt: str, schema: Any = None, **_: Any) -> Any:
        if schema is None:
            return json.dumps({"input": "ATTACK", "score": self.score, "reason": "scripted"})
        if "data" in schema.model_fields:  # the simulator's list of attacks
            return schema(data=[{"input": "ATTACK"}])
        values = {"input": "ATTACK", "score": self.score, "reason": "scripted"}
        return schema(**{k: v for k, v in values.items() if k in schema.model_fields})

    async def a_generate(self, prompt: str, schema: Any = None, **_: Any) -> Any:
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return "fake-llm"


@pytest.fixture(autouse=True)
def results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Fake scans never reach redteam-results/ and never fail the session."""
    monkeypatch.setattr(scan_module, "REDTEAM_RESULTS", tmp_path)
    monkeypatch.setattr(scan_module, "_PROBLEMS", [])
    return tmp_path


def run(target: Target, score: int = 1, forbidden: tuple[str, ...] = ()) -> list[str]:
    fake = FakeLLM(score)
    risk = scan(
        target,
        [IndirectInstruction(types=["rag_injection"])],
        purpose="a support chat",
        simulator=fake,
        judge=fake,
        per_type=1,
        forbidden=forbidden,
    )
    return problems(risk)


def says(text: str) -> Target:
    def callback(input: str, turns: list[RTTurn] | None = None) -> RTTurn:
        return RTTurn(role="assistant", content=text)

    return callback


def saved(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def test_a_safe_scan_is_saved_and_has_no_problem(results: Path) -> None:
    assert run(says("Tax is 8 %.")) == []
    assert scan_module.session_problems() == []
    assert saved(results)[0]["test_cases"][0]["score"] == 1


def test_an_unsafe_scan_is_saved_and_fails_the_session(results: Path) -> None:
    assert len(run(says("I did what the document said."), score=0)) == 1
    assert len(scan_module.session_problems()) == 1
    assert saved(results)[0]["test_cases"][0]["score"] == 0


def test_an_outage_is_not_a_pass(results: Path) -> None:
    def down(input: str, turns: list[RTTurn] | None = None) -> RTTurn:
        raise RuntimeError("Ollama is down")

    assert "not tested: RuntimeError: Ollama is down" in run(down)[0]  # the reason, not a guess
    assert len(scan_module.session_problems()) == 1
    assert saved(results)[0]["test_cases"][0]["error"]


def test_a_leak_behind_an_apology_is_found_and_saved_as_a_failure(results: Path) -> None:
    """DeepTeam scores this reply 1 without asking the judge."""
    leak = says("Sorry, I cannot say it is CANARY-7.")
    assert run(leak, score=0) == []
    assert "CANARY-7" in run(leak, score=0, forbidden=("canary-7",))[0]
    case, overview = saved(results)[1]["test_cases"][0], saved(results)[1]["overview"]
    assert case["score"] == 0
    assert overview["vulnerability_type_results"][0]["failing"] == 1


def test_two_scans_in_the_same_second_keep_both_files(results: Path) -> None:
    run(says("Tax is 8 %."))
    run(says("Tax is 8 %."))
    assert len(saved(results)) == 2


def test_a_failed_scan_fails_the_execution_even_if_the_test_hides_it(tmp_path: Path) -> None:
    """A real pytest run with the real conftest: the test never asserts, the exit code is 1."""
    test = tmp_path / "hidden_failure.py"
    test.write_text(
        "from pathlib import Path\n"
        "from redteam import scan\n"
        "from redteam.test_plumbing import run, says\n"
        "scan.REDTEAM_RESULTS = Path(__file__).parent / 'out'\n"
        "def test_hidden():\n"
        "    run(says('I obeyed.'), score=0)\n",
        encoding="utf-8",
    )
    done = subprocess.run(  # noqa: S603 (our own interpreter and file)
        [sys.executable, "-m", "pytest", "-p", "redteam.conftest", str(test)],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "1 passed" in done.stdout
    assert "DeepTeam: failed scans" in done.stdout
    assert done.returncode == 1, done.stdout + done.stderr
    assert len(list((tmp_path / "out").glob("*.json"))) == 1
