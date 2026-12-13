"""The DeepEval aggregate report: recorded-shape JSON in, counts and HTML out."""

import json
from pathlib import Path
from typing import Any

import pytest

from utils.generate_report import main


def _case(name: str, *, success: bool, flaky: bool = False, text: str = "out") -> dict[str, Any]:
    metric = {"name": f"M-{name}", "score": 0.5, "threshold": 0.7, "success": False}
    if success and not flaky:
        metric |= {"score": 0.9, "success": True}
    return {
        "name": name,
        "input": "in",
        "actualOutput": text,
        "success": success,
        "metricsData": [metric | {"flaky": flaky, "reason": "why"}],
    }


def _write(folder: Path, stamp: str, *cases: dict[str, Any]) -> Path:
    path = folder / f"test_run_{stamp}.json"
    path.write_text(json.dumps({"testCases": cases, "runDuration": 3.0}), encoding="utf-8")
    return path


def test_every_run_is_counted_and_an_identical_one_only_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, "20261212_100000", _case("good", success=True))
    _write(tmp_path, "20261212_100000_2", _case("good", success=True))
    _write(tmp_path, "20261212_110000", _case("bad", success=False))
    out = tmp_path / "html" / "r.html"
    assert main([str(tmp_path), "-o", str(out)]) == 0
    assert "3 run file(s) (1 duplicate), 2 test case(s) — 1 passed / 1 failed" in (
        capsys.readouterr().out
    )
    assert "duplicate of test_run_20261212_100000" in out.read_text(encoding="utf-8")


def test_latest_takes_the_newest_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, "20261212_100000", _case("good", success=True))
    _write(tmp_path, "20261212_110000", _case("bad", success=False))
    main([str(tmp_path), "--latest", "1", "-o", str(tmp_path / "r.html")])
    assert "1 test case(s) — 0 passed / 1 failed" in capsys.readouterr().out


def test_a_report_only_metric_is_labelled_and_text_is_escaped(tmp_path: Path) -> None:
    case = _case("shown", success=True, flaky=True, text="<script>alert(1)</script>")
    out = tmp_path / "r.html"
    main([str(_write(tmp_path, "20261212_100000", case)), "-o", str(out)])
    page = out.read_text(encoding="utf-8")
    assert "False (report only)" in page
    assert "<script>alert(1)" not in page


def test_no_results_is_an_error(tmp_path: Path) -> None:
    assert main([str(tmp_path)]) == 1
