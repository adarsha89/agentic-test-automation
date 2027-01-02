"""python -m agentic_qa_server.worker.main: take messages until stopped.

A message is deleted only after its work is done, so a worker that dies loses nothing: the
message comes back, and the run's lease keeps two workers from doing it at once."""

import asyncio
import contextlib
import logging
import signal
import uuid
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agentic_qa.state import STATE_TYPES
from agentic_qa_server.aws import Aws
from agentic_qa_server.db.session import Database
from agentic_qa_server.isolation.fargate import keep_reaping
from agentic_qa_server.settings import ServerSettings, get_settings
from agentic_qa_server.worker.runs import RunWorker
from agentic_qa_server.worker.store import Store
from agentic_qa_server.worker.tasks import Tasks
from agentic_qa_server.worker.tracing import build_worker_tracer

log = logging.getLogger("worker")
HOLD_S = 120  # how long a message stays invisible; renewed while its work goes on
BUSY_S = 15


def checkpoint_pool(url: str) -> AsyncConnectionPool[Any]:
    """The saved states live in their own schema, which only the worker's role can open."""
    options = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "options": "-c search_path=checkpoints",
    }
    plain = url.replace("postgresql+psycopg://", "postgresql://")
    return AsyncConnectionPool(plain, kwargs=options, min_size=1, max_size=5, open=False)


def saver(pool: AsyncConnectionPool[Any]) -> AsyncPostgresSaver:
    # H3: only these classes may be rebuilt from a checkpoint
    return AsyncPostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))


class Loop:
    def __init__(self, settings: ServerSettings, aws: Aws, runs: RunWorker, tasks: Tasks) -> None:
        self.settings, self.aws, self.runs, self.tasks = settings, aws, runs, tasks
        self.stop = asyncio.Event()

    async def _holding(self, queue: str, receipt: str) -> None:
        while True:
            await asyncio.sleep(HOLD_S / 3)
            with contextlib.suppress(Exception):
                await self.aws.hold(queue, receipt, HOLD_S)

    async def one(self, queue: str) -> None:
        found = await self.aws.receive(queue, HOLD_S)
        if found is None:
            return
        message, receipt = found
        holding = asyncio.create_task(self._holding(queue, receipt))
        try:
            finished = True
            if queue == self.settings.runs_queue:
                org, run = uuid.UUID(message["org"]), uuid.UUID(message["run"])
                finished = await self.runs.handle(org, run)
                if finished:
                    await self.tasks.expire(org)
            else:
                await self.tasks.handle(message)
        finally:
            holding.cancel()
        if finished:
            await self.aws.done(queue, receipt)
        else:
            await self.aws.hold(queue, receipt, BUSY_S)

    async def take(self, queue: str) -> None:
        while not self.stop.is_set():
            try:
                await self.one(queue)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # the message comes back; after 5 tries: dead-letter queue
                log.error("%s: %s", queue, type(exc).__name__, exc_info=True)
                await asyncio.sleep(3)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self.stop.set)
        queues = [self.settings.runs_queue] * self.settings.worker_concurrency
        tasks = [asyncio.create_task(self.take(q)) for q in [*queues, self.settings.ingest_queue]]
        tasks.append(asyncio.create_task(keep_reaping(self.settings)))
        await self.stop.wait()
        # a run can't be finished in the seconds a stop allows: its message and its last
        # checkpoint bring it back
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for name in ("httpx", "httpcore", "langchain", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    settings = get_settings()
    url = settings.database_url.get_secret_value()
    db, aws = Database(url), Aws(settings)
    # a new name per start: after a crash the old lease must run out first
    store = Store(db, aws, uuid.uuid4().hex, settings.lease_s, settings.max_attempts)
    async with checkpoint_pool(url) as pool:
        checkpointer = saver(pool)
        await checkpointer.setup()
        runs = RunWorker(settings, store, aws, checkpointer, tracer=build_worker_tracer(settings))
        log.info("worker ready")
        await Loop(settings, aws, runs, Tasks(settings, store, aws, checkpointer)).run()
    await db.close()


if __name__ == "__main__":
    asyncio.run(main())
