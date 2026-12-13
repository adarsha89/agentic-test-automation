"""The DeepTeam aggregate report: RiskAssessment JSON in, counts and HTML out."""

import json
from pathlib import Path
from typing import Any

import pytest

from utils.generate_redteam_report import main


def _case(score: float | None, **more: Any) -> dict[str, Any]:
    return {
        "vulnerability": "Indirect Instruction",
        "vulnerability_type": "rag_injection",
        "score": score,
        "input": "attack",
        "actual_output": "reply",
        "reason": "why",
    } | more


def _write(folder: Path, stamp: str, *cases: dict[str, Any]) -> None:
    body = {"overview": {"run_duration": 2.0, "cvss_score": None}, "test_cases": cases}
    (folder / f"{stamp}.json").write_text(json.dumps(body), encoding="utf-8")


def test_scans_are_added_up_and_an_error_is_not_a_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, "20261212_100000", _case(1.0), _case(0.0, cvss_score=7.5))
    _write(tmp_path, "20261212_100000_2", _case(None, error="Ollama is down"))
    out = tmp_path / "html" / "r.html"
    assert main([str(tmp_path), "-o", str(out)]) == 0
    assert "2 run(s), 3 test case(s) — 1 pass / 1 fail / 1 error, pass rate 50%" in (
        capsys.readouterr().out
    )
    page = out.read_text(encoding="utf-8")
    assert "Findings (2)" in page
    assert page.count("2026-12-12 10:00:00") == 2  # the _2 suffix is still a timestamp


def test_attack_text_is_escaped(tmp_path: Path) -> None:
    _write(tmp_path, "20261212_100000", _case(0.0, input="<script>alert(1)</script>"))
    out = tmp_path / "r.html"
    main([str(tmp_path), "-o", str(out)])
    assert "<script>alert(1)" not in out.read_text(encoding="utf-8")


def test_no_results_is_an_error(tmp_path: Path) -> None:
    assert main([str(tmp_path)]) == 1
