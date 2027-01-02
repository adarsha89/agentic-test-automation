"""Runs across workers: pause, restart, crash, double answers. Real Postgres checkpoints."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, LLMResult
from sqlalchemy import text

from agentic_qa.config import Settings
from agentic_qa_server.aws import Aws
from agentic_qa_server.db.session import Database
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.config import work_root
from agentic_qa_server.worker.main import checkpoint_pool, saver
from agentic_qa_server.worker.runs import BudgetUsedUp, Meter, RunWorker
from agentic_qa_server.worker.store import Store
from tests.server.conftest import DRY, Client, member, url

URL = ("aqa_worker", "worker")


class Workers:
    """Makes workers that share nothing but the database and S3."""

    def __init__(self, settings: ServerSettings, aws: Aws, db: Database, pool: Any) -> None:
        self.settings, self.aws, self.db, self.pool = settings, aws, db, pool

    def new(self) -> RunWorker:
        store = Store(self.db, self.aws, uuid.uuid4().hex, 90, 3)
        return RunWorker(self.settings, store, self.aws, saver(self.pool))


@pytest.fixture
async def workers(
    pg: str, settings: ServerSettings, aws: Aws, sandbox_settings: Settings
) -> AsyncIterator[Workers]:
    db = Database(url(*URL))
    async with checkpoint_pool(url(*URL)) as pool:
        await saver(pool).setup()
        yield Workers(settings, aws, db, pool)
    await db.close()


async def start(who: Client) -> tuple[uuid.UUID, uuid.UUID]:
    run = await who.ok("POST", f"{who.at}/runs", json=DRY)
    return uuid.UUID(who.org), uuid.UUID(run["id"])


async def look(who: Client, run: uuid.UUID) -> Any:
    return await who.ok("GET", f"/orgs/{who.org}/runs/{run}")


def yes(seen: Any, **extra: Any) -> dict[str, Any]:
    keys = {k: seen[k] for k in ("question_id", "content_hash")}
    return {**keys, "approved": True, **extra}


async def test_a_run_survives_the_worker_that_started_it(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    assert await workers.new().handle(org, run)
    seen = await look(ann, run)
    assert seen["status"] == "waiting" and seen["question"]["kind"] == "approve_scripts"
    assert "code" in seen["question"]["files"][0]  # the code, not only its name
    assert not work_root(run).exists()  # nothing is left in the worker

    path = f"/orgs/{ann.org}/runs/{run}"
    await ann.ok("POST", f"{path}/decision", json=yes(seen, comment="fine"))
    assert await workers.new().handle(org, run)  # another worker, days later
    done = await look(ann, run)
    assert done["status"] == "done", done["error"]
    assert [f["label"] for f in done["files"]] == ["Run report", "Report"]  # dry: no tests
    log = await ann.ok("GET", f"/orgs/{ann.org}/audit")
    [decision] = [e for e in log if e["action"] == "run.decided"]
    assert decision["actor"] == ann.email and decision["content_hash"] == seen["content_hash"]


async def test_an_approval_works_once(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    await workers.new().handle(org, run)
    seen = await look(ann, run)
    path = f"/orgs/{ann.org}/runs/{run}/decision"
    second = await member(ann, "reviewer")
    both = await asyncio.gather(
        ann.call("POST", path, json=yes(seen)), second.call("POST", path, json=yes(seen))
    )
    assert sorted(a.status_code for a in both) == [202, 409]


async def test_only_what_was_on_the_screen_can_be_approved(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    await workers.new().handle(org, run)
    seen = await look(ann, run)
    path = f"/orgs/{ann.org}/runs/{run}/decision"
    wrong = await ann.call("POST", path, json={**yes(seen), "content_hash": "0" * 64})
    assert wrong.status_code == 409
    tester = await member(ann, "tester")
    assert (await tester.call("POST", path, json=yes(seen))).status_code == 403


async def test_a_duplicate_message_does_nothing(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    one, two = workers.new(), workers.new()
    answers = await asyncio.gather(one.handle(org, run), two.handle(org, run))
    assert True in answers
    assert await one.handle(org, run)  # waiting for a person: the message is dropped
    events = await _events(workers, org, run)
    assert events.count("automation") == 1


async def _events(workers: Workers, org: uuid.UUID, run: uuid.UUID) -> list[str]:
    async with workers.db.tenant(org) as s:
        rows = await s.execute(
            text("SELECT step FROM app.run_events WHERE run_id = :r ORDER BY id"), {"r": run}
        )
        return [r.step for r in rows]


async def test_a_worker_that_dies_between_steps(
    ann: Client, workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process ends without a goodbye: no status change, the lease just runs out."""
    org, run = await start(ann)
    await workers.new().handle(org, run)
    seen = await look(ann, run)
    await ann.ok("POST", f"/orgs/{ann.org}/runs/{run}/decision", json=yes(seen))

    dying = workers.new()
    real = dying.store.event

    async def power_cut(o: uuid.UUID, r: uuid.UUID, step: str, detail: str) -> None:
        await real(o, r, step, detail)
        if step == "execution":
            raise asyncio.CancelledError

    monkeypatch.setattr(dying.store, "event", power_cut)
    with pytest.raises(asyncio.CancelledError):
        await dying.handle(org, run)
    other = workers.new()
    assert await other.handle(org, run) is False  # the lease still holds: later
    async with workers.db.tenant(org) as s:
        await s.execute(text("UPDATE app.runs SET lease_until = now() - interval '1 second'"))
    assert await other.handle(org, run)
    assert (await look(ann, run))["status"] == "done"
    assert (await _events(workers, org, run)).count("execution") <= 2


async def test_one_run_at_a_time_per_workspace(ann: Client, workers: Workers) -> None:
    org, first = await start(ann)
    _, second = await start(ann)
    holder = workers.new()
    assert (await holder.store.claim(org, first)).run is not None
    claim = await workers.new().store.claim(org, second)
    assert claim.run is None and claim.busy


async def test_a_run_that_keeps_killing_workers_is_failed(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    for _ in range(4):
        await workers.new().store.claim(org, run)
        async with workers.db.tenant(org) as s:
            await s.execute(text("UPDATE app.runs SET lease_until = now() - interval '1 second'"))
    assert (await look(ann, run))["status"] == "failed"


async def test_cancel(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    await workers.new().handle(org, run)
    await ann.ok("POST", f"/orgs/{ann.org}/runs/{run}/cancel")
    assert (await look(ann, run))["status"] == "cancelled"
    assert await workers.new().handle(org, run)
    assert (await look(ann, run))["status"] == "cancelled"


async def test_reject_changes_nothing(ann: Client, workers: Workers) -> None:
    org, run = await start(ann)
    await workers.new().handle(org, run)
    seen = await look(ann, run)
    body = {**yes(seen), "approved": False}
    await ann.ok("POST", f"/orgs/{ann.org}/runs/{run}/decision", json=body)
    await workers.new().handle(org, run)
    assert (await look(ann, run))["status"] == "rejected"
    assert "execution" not in await _events(workers, org, run)


async def test_cached_tokens_have_their_own_price_on_the_run_page(
    ann: Client, workers: Workers, settings: ServerSettings
) -> None:
    settings.__dict__.update(  # the app has this object; it is read-only
        price_input_per_mtok=3,
        price_output_per_mtok=15,
        price_cache_read_per_mtok=0.3,
        price_cache_write_per_mtok=3.75,
    )
    org, run = await start(ann)
    store = workers.new().store
    await store.claim(org, run)
    meter = Meter(5_000_000)
    usage: UsageMetadata = {
        "input_tokens": 3_000_000,
        "output_tokens": 100_000,
        "total_tokens": 3_100_000,
        "input_token_details": {"cache_read": 1_000_000, "cache_creation": 1_000_000},
    }
    answer = ChatGeneration(message=AIMessage("x", usage_metadata=usage))
    meter.on_llm_end(LLMResult(generations=[[answer]]))
    assert meter.left == 1_900_000  # cached tokens are not counted twice
    assert await store.beat(org, run, meter.take())
    seen = await look(ann, run)
    assert seen["cost_usd"] == pytest.approx(3 + 0.3 + 3.75 + 1.5)
    assert meter.take() == (0, 0, 0, 0)


def test_the_budget_is_checked_before_a_model_call() -> None:
    meter = Meter(0)
    with pytest.raises(BudgetUsedUp):
        meter.on_chat_model_start({}, [])


async def test_the_tests_go_back_with_a_comment_twice_at_most(
    ann: Client, workers: Workers
) -> None:
    # 2026-12-17: "Review the tests" may send the tests back to be rewritten, twice
    org, run = await start(ann)
    await workers.new().handle(org, run)
    path = f"/orgs/{ann.org}/runs/{run}/decision"
    seen = await look(ann, run)
    assert seen["question"]["changes_left"] == 2
    change = {**yes(seen), "approved": False, "request_changes": True}
    assert (await ann.call("POST", path, json=change)).status_code == 422  # no comment

    for left, comment in ((1, "use the menu"), (0, "check the price")):
        await ann.ok("POST", path, json={**change, "comment": comment})
        assert await workers.new().handle(org, run)
        seen = await look(ann, run)
        assert seen["question"]["kind"] == "approve_scripts"
        assert seen["question"]["changes_left"] == left
        assert seen["question"]["change_requests"][-1] == comment
        change = {**yes(seen), "approved": False, "request_changes": True}

    third = await ann.call("POST", path, json={**change, "comment": "and once more"})
    assert third.status_code == 409  # approve or reject now
    log = await ann.ok("GET", f"/orgs/{ann.org}/audit")
    assert [e["action"] for e in log].count("run.changes_requested") == 2
    await ann.ok("POST", path, json=yes(seen))
    assert await workers.new().handle(org, run)
    assert (await look(ann, run))["status"] == "done"


async def test_the_change_plan_goes_back_with_a_comment_twice_at_most(
    ann: Client, workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    from agentic_qa.agents.stubs import stub_nodes
    from tests.test_graph import CHANGE_PLAN

    nodes = dataclasses.replace(stub_nodes(), repo_analysis=lambda state: _plan(CHANGE_PLAN))
    monkeypatch.setattr("agentic_qa.engine.compose.stub_nodes", lambda: nodes)
    org, run = await start(ann)
    await workers.new().handle(org, run)
    path = f"/orgs/{ann.org}/runs/{run}/decision"
    seen = await look(ann, run)
    assert seen["question"]["kind"] == "approve_change_plan"
    assert seen["question"]["scenarios"] and seen["question"]["changes_left"] == 2
    change = {**yes(seen), "approved": False, "request_changes": True}
    assert (await ann.call("POST", path, json=change)).status_code == 422  # no comment
    for left, comment in ((1, "use login.spec.ts"), (0, "no new page object")):
        await ann.ok("POST", path, json={**change, "comment": comment})
        assert await workers.new().handle(org, run)
        seen = await look(ann, run)
        assert seen["question"]["kind"] == "approve_change_plan"
        assert seen["question"]["changes_left"] == left
        assert seen["question"]["change_requests"][-1] == comment
        change = {**yes(seen), "approved": False, "request_changes": True}
    third = await ann.call("POST", path, json={**change, "comment": "and once more"})
    assert third.status_code == 409  # approve or reject now
    await ann.ok("POST", path, json=yes(seen))
    assert await workers.new().handle(org, run)
    assert (await look(ann, run))["question"]["kind"] == "approve_scripts"


def _plan(plan: Any) -> dict[str, Any]:
    return {"change_plan": plan}


async def test_a_repair_is_tried_only_when_a_failed_run_offers_it(
    ann: Client, workers: Workers
) -> None:
    # D117: "Review the failed run": approve, try a repair, or request changes
    org, run = await start(ann)
    await workers.new().handle(org, run)
    path = f"/orgs/{ann.org}/runs/{run}/decision"
    seen = await look(ann, run)
    repair = {**yes(seen), "approved": False, "try_healing": True}
    assert (await ann.call("POST", path, json=repair)).status_code == 422  # reviewing the tests

    async def question(healable: str) -> None:  # a dry run never fails: change its question
        async with workers.db.tenant(org) as db:
            await db.execute(
                text("update app.runs set question = cast(:q as jsonb) where id = :id"),
                {"q": f'{{"kind": "review_failures", "healable": {healable}}}', "id": run},
            )

    await question("[]")
    assert (await ann.call("POST", path, json=repair)).status_code == 409
    await question('["SC-1"]')
    both = {**repair, "approved": True}
    assert (await ann.call("POST", path, json=both)).status_code == 422
    await ann.ok("POST", path, json=repair)
    async with workers.db.tenant(org) as db:
        stored = await db.execute(text("select answer from app.runs where id = :id"), {"id": run})
        value = stored.scalar_one()["value"]
    assert value["try_healing"] is True and value["approved"] is False
    log = await ann.ok("GET", f"/orgs/{ann.org}/audit")
    assert [e["action"] for e in log].count("run.repair_requested") == 1


async def test_bugs_are_filed_from_the_test_review_only_when_the_run_files_bugs(
    ann: Client, workers: Workers
) -> None:
    # 2026-12-18: "File these as bugs". A dry run files nothing, so the API refuses it and
    # the question stays open; filing itself is tested in tests/agents/test_mismatch_bugs.py
    org, run = await start(ann)
    await workers.new().handle(org, run)
    path = f"/orgs/{ann.org}/runs/{run}/decision"
    seen = await look(ann, run)
    bug = {"scenario_ids": ["SC-1"], "summary": "Price is wrong", "description": "See the page"}
    asked = {**yes(seen), "approved": False, "file_bugs": [bug]}
    assert (await ann.call("POST", path, json=asked)).status_code == 409
    bad = {**asked, "file_bugs": [{**bug, "summary": ""}]}
    assert (await ann.call("POST", path, json=bad)).status_code == 422
    again = await look(ann, run)
    assert again["status"] == "waiting" and again["question_id"] == seen["question_id"]
