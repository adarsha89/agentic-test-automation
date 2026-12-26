"""A failed or cancelled run still gets its two-item run report."""

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from agentic_qa.reporting.outcome import RUN_REPORT_HTML
from agentic_qa.state import NodeEvent
from agentic_qa_server.db.models import Run
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.files import WorkFolder
from agentic_qa_server.worker.runs import TIME_LIMIT, Meter, RunWorker
from tests.integrations.data import state


class Kept:
    """The store's side of `_end`: what is stored for the run page."""

    values: dict[str, Any]

    async def beat(self, *_: Any) -> bool:
        return True

    async def release(self, *_: Any, **values: Any) -> bool:
        self.values = values
        return True

    async def event(self, *_: Any) -> None:
        return None


class Saved:
    """A checkpointer holding these channel values, or nothing."""

    def __init__(self, values: dict[str, Any] | None) -> None:
        self.values = values

    async def aget_tuple(self, _: Any) -> Any:
        if self.values is None:
            return None
        return SimpleNamespace(checkpoint={"channel_values": self.values})


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def publish(_: WorkFolder, folder: Path, files: list[tuple[str, str]]) -> Any:
        seen.extend((folder / name).read_text() for _, name in files)
        return [{"label": label, "path": name} for label, name in files]

    monkeypatch.setattr(WorkFolder, "publish", publish)
    return seen


def worker(settings: ServerSettings, saved: dict[str, Any] | None) -> tuple[RunWorker, Kept]:
    kept = Kept()
    return RunWorker(settings, cast(Any, kept), cast(Any, None), cast(Any, Saved(saved))), kept


def run(outcome: dict[str, Any] | None = None, **request: Any) -> Run:
    return Run(
        id=uuid.uuid4(),
        org_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        title="Login",
        request={"mode": "create", "story": "s", "file_bugs": True, **request},
        outcome=outcome,
    )


def details(kept: Kept) -> list[tuple[str, bool]]:
    return [(a["question"], a["done"]) for a in kept.values["outcome"]["run_report"]]


async def test_failed_before_any_checkpoint(settings: ServerSettings, published: list[str]) -> None:
    w, kept = worker(settings, None)
    await w._end(run(), Meter(1), "failed", "The runner stopped.")
    assert kept.values["status"] == "failed"
    assert details(kept) == [("Were test cases created?", False), ("Were bugs logged?", False)]
    assert kept.values["outcome"]["files"] == [{"label": "Run report", "path": RUN_REPORT_HTML}]
    [page] = published
    assert "failed before its first step: The runner stopped." in page


async def test_failed_after_the_tests_were_written(
    settings: ServerSettings, published: list[str]
) -> None:
    saved = state(events=[NodeEvent(node="execution", detail="run=1")]).model_dump()
    w, kept = worker(settings, {**saved, "__start__": None})  # not a state field: ignored
    await w._end(run(), Meter(1), "failed", "GitHub is down")
    tests = kept.values["outcome"]["run_report"][0]
    assert tests["done"] and "after the step 'execution': GitHub is down" in tests["detail"]


async def test_time_limit(settings: ServerSettings, published: list[str]) -> None:
    w, kept = worker(settings, None)
    await w._end(run(), Meter(1), "cancelled", "", why=TIME_LIMIT)
    assert kept.values["error"] == ""
    assert "reached its time limit" in kept.values["outcome"]["run_report"][0]["detail"]


async def test_what_a_pause_showed_is_kept(settings: ServerSettings, published: list[str]) -> None:
    w, kept = worker(settings, None)
    earlier = {"summary": "1 of 2 passed", "files": [{"label": "Report", "path": "report.html"}]}
    await w._end(run(earlier), Meter(1), "cancelled", "")
    outcome = kept.values["outcome"]
    assert outcome["summary"] == "1 of 2 passed"
    assert [f["label"] for f in outcome["files"]] == ["Run report", "Report"]


async def test_a_report_that_fails_does_not_stop_the_ending(
    settings: ServerSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_: Any) -> Any:
        raise OSError("S3 is down")

    monkeypatch.setattr(WorkFolder, "publish", broken)
    w, kept = worker(settings, None)
    await w._end(run(), Meter(1), "failed", "x")
    assert kept.values["status"] == "failed" and "outcome" not in kept.values


def test_a_refused_repository_plan_is_explained_to_the_customer() -> None:
    from agentic_qa.agents.repo_analysis import RepoAnalysisError
    from agentic_qa_server.worker.runs import _evidence, _plain

    exc = RepoAnalysisError("no plan", problems="item 2: x", attempts=[{"attempt": 1}] * 3)
    assert "after 3 attempts" in _plain(exc) and "Why it was refused: item 2: x" in _plain(exc)
    assert _evidence(exc)[0][1] == "rejected-change-plan.json"
    assert _evidence(ValueError("x")) == []
