import json
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_qa.config import SANDBOX_ROOT, Settings
from agentic_qa.reporting.report import (
    HISTORY_FILE,
    Link,
    Section,
    Table,
    append_history,
    build_sections,
    prompt_comparison,
    read_history,
    render_html,
    render_markdown,
    run_summary,
    usage_rows,
    write_report,
)
from agentic_qa.state import ModelUsage, QualityReport, StorySource, WorkflowState
from tests.integrations.data import BUG, FAILED, GREEN, state

V1 = "failure_analysis@v1#aaaaaaaaaaaa/11111111"
V2 = "failure_analysis@v2#bbbbbbbbbbbb/22222222"


@pytest.fixture
def settings() -> Iterator[Settings]:
    root = SANDBOX_ROOT / "pytest" / uuid.uuid4().hex[:12]
    try:
        yield Settings(reports_dir=root / "reports", sandbox_dir=root / "runs")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _usage(node: str, version: str, tin: int, tout: int, cached: int | None) -> ModelUsage:
    return ModelUsage(
        node=node,
        prompt_version=version,
        input_tokens=tin,
        output_tokens=tout,
        cached_input_tokens=cached,
    )


def _full_state() -> WorkflowState:
    return state(
        execution=GREEN,
        run_history=[FAILED, GREEN],
        diagnoses=(BUG,),
        prompt_versions={"failure_analysis": V1},
        usage=[_usage("failure_analysis", V1, 1000, 100, None)],
        quality=QualityReport(scores={"pass_rate": 1.0}, summary="pass_rate=1.00"),
    )


def test_usage_cost_and_cache_per_node() -> None:
    s = state(
        usage=[
            _usage("requirement", "r@v1", 1_000_000, 500_000, None),
            _usage("test_design", "t@v1", 800, 200, 600),
            _usage("test_design", "t@v1", 200, 100, 0),
        ]
    )
    priced = Settings(price_input_per_mtok=3.0, price_output_per_mtok=15.0)
    rows = {r[0]: r for r in usage_rows(s, priced)}
    assert rows["requirement"][2:] == ("1", "1000000", "500000", "n/a", "$10.5000")
    assert rows["test_design"][2:6] == ("2", "1000", "300", "0.60")  # 600 cached / 1000
    assert usage_rows(s, Settings())[0][-1] == "$0.0000"  # local model


def test_prompt_versions_are_compared_across_runs() -> None:
    history: list[dict[str, Any]] = [
        {
            "prompt_versions": {"failure_analysis": V1},
            "first_run_pass_rate": 0.5,
            "usage": {"failure_analysis": {"calls": 2, "input": 1000, "output": 200}},
        },
        {
            "prompt_versions": {"failure_analysis": V1},
            "first_run_pass_rate": 1.0,
            "usage": {"failure_analysis": {"calls": 2, "input": 1000, "output": 200}},
        },
        {"prompt_versions": {"failure_analysis": V2}, "first_run_pass_rate": None, "usage": {}},
    ]
    assert prompt_comparison(history) == [
        ("failure_analysis", V1, "2", "0.75", "600"),
        ("failure_analysis", V2, "1", "n/a", "n/a"),
    ]


def test_the_history_survives_a_torn_line(settings: Settings) -> None:
    append_history(settings.reports_dir, {"run_id": "a"})
    with (settings.reports_dir / HISTORY_FILE).open("a") as f:
        f.write('{"run_id": "b", "pro')  # a run killed mid-write
    append_history(settings.reports_dir, {"run_id": "c"})
    assert [h["run_id"] for h in read_history(settings.reports_dir)] == ["a", "c"]


def test_run_summary_has_first_and_final_pass_rate() -> None:
    summary = run_summary(_full_state())
    assert summary["first_run_pass_rate"] == 0.0 and summary["final_pass_rate"] == 1.0
    assert summary["usage"] == {"failure_analysis": {"calls": 1, "input": 1000, "output": 100}}
    json.dumps(summary)  # one JSON line


def test_sections_follow_the_story_to_quality(settings: Settings) -> None:
    titles = [s.title for s in build_sections(_full_state(), settings, [])]
    assert titles == [
        "Summary",
        "Story",
        "Test plan",
        "Scripts and page objects",
        "Runs",
        "Results of run 2",
        "Failure diagnoses",
        "Quality",
        "Model usage per agent",
        "Event trail",
    ]


def test_the_story_section_lists_every_source(settings: Settings) -> None:
    sources = (
        StorySource(kind="jira", ref="KAN-7", chars=120),
        StorySource(kind="confluence", ref="123", title="Login spec", chars=8040, truncated=True),
    )
    sections = build_sections(state(sources=sources), settings, [])
    story = next(s for s in sections if s.title == "Story")
    assert story.lines[:2] == [
        "- jira `KAN-7` (120 chars)",
        "- confluence `123` Login spec (8040 chars, cut)",
    ]


def test_html_escapes_run_text_and_links() -> None:
    sections = [
        Section(
            "<b>x</b>",
            ["<script>alert(1)</script>"],
            Table(("a", "b"), [("<img src=x>", Link("trace", 'x".zip'))]),
        )
    ]
    page = render_html(sections, "t")
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "<img" not in page and 'href="x&quot;.zip"' in page


def test_markdown_cells_cannot_break_the_table() -> None:
    md = render_markdown([Section("s", [], Table(("a",), [("x | y\nz",)]))], "t")
    assert "| x \\| y z |" in md


def test_write_report_records_the_run_then_compares(settings: Settings, tmp_path: Path) -> None:
    md, page = write_report(_full_state(), settings, tmp_path / "run")
    text = md.read_text()
    assert "## Prompt versions compared (all recorded runs)" in text
    assert f"| failure_analysis | {V1} | 1 | 0.00 |" in text
    assert "| SC-2 | product_bug |" in text
    assert page.read_text().startswith("<!DOCTYPE html>")
    assert len(read_history(settings.reports_dir)) == 1
