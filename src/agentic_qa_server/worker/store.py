"""The worker's database work: leases, progress, secrets. Every call is one short transaction."""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import func, or_, select, update

from agentic_qa.cost import cache_tokens
from agentic_qa_server.aws import Aws
from agentic_qa_server.db.models import Audit, Member, Org, Run, RunEvent, Secret, Upload, now
from agentic_qa_server.db.session import Database

LIVE = ("queued", "running")
# Tokens: input, output, and of the input: read from the provider's cache, written to it
Used = tuple[int, int, int, int]


@dataclass(frozen=True)
class Claim:
    run: Run | None  # None: nothing to do for this message
    busy: bool = False  # True: try this message again later


class Store:
    def __init__(self, db: Database, aws: Aws, worker: str, lease_s: int, attempts: int) -> None:
        self.db, self.aws, self.worker = db, aws, worker
        self._lease = timedelta(seconds=lease_s)
        self._attempts = attempts

    async def claim(self, org: uuid.UUID, run_id: uuid.UUID) -> Claim:
        """One worker per run, one run at a time per workspace (a customer's test site keeps
        its data), at most max_active_runs per organisation. Locked, so duplicates are harmless."""
        async with self.db.tenant(org) as s:
            settings = await s.get(Org, org)
            if settings is None:
                return Claim(None)
            # serialises claims of one organisation; released at the end of this transaction
            await s.execute(select(func.pg_advisory_xact_lock(org.int % 2**63)))
            run = await s.get(Run, run_id, with_for_update=True)
            if run is None or run.status not in LIVE:
                return Claim(None)
            if run.lease_until is not None and run.lease_until > now():
                return Claim(None, busy=run.lease_owner != self.worker)
            others = select(Run).where(Run.lease_until > now(), Run.id != run_id)
            active = list(await s.scalars(others))
            if len(active) >= settings.max_active_runs or any(
                r.workspace_id == run.workspace_id for r in active
            ):
                return Claim(None, busy=True)
            if run.cancel_requested:
                run.status, run.finished_at = "cancelled", now()
                return Claim(None)
            # counts only attempts without progress: finish_step() and pause() reset it
            run.attempts += 1
            if run.attempts > self._attempts:
                run.status, run.finished_at = "failed", now()
                run.error = "This run stopped unexpectedly several times. Start it again."
                return Claim(None)
            run.status = "running"
            run.lease_owner, run.lease_until = self.worker, now() + self._lease
            return Claim(run)

    async def beat(self, org: uuid.UUID, run_id: uuid.UUID, used: Used) -> bool:
        """Keep the lease and record the tokens. False: stop (cancelled, or no longer ours)."""
        async with self.db.tenant(org) as s:
            done = await s.execute(
                update(Run)
                .where(Run.id == run_id, Run.lease_owner == self.worker, Run.status == "running")
                .values(
                    lease_until=now() + self._lease,
                    input_tokens=Run.input_tokens + used[0],
                    output_tokens=Run.output_tokens + used[1],
                    cache_read_tokens=Run.cache_read_tokens + used[2],
                    cache_write_tokens=Run.cache_write_tokens + used[3],
                )
                .returning(Run.cancel_requested)
            )
            cancelled = done.scalar_one_or_none()
            return cancelled is False

    async def change(self, org: uuid.UUID, run_id: uuid.UUID, **values: Any) -> bool:
        """Only while this worker holds the run: a late worker can't overwrite a newer state."""
        async with self.db.tenant(org) as s:
            done = await s.execute(
                update(Run)
                .where(Run.id == run_id, Run.lease_owner == self.worker)
                .values(**values)
                .returning(Run.id)
            )
            return done.scalar_one_or_none() is not None

    async def release(self, org: uuid.UUID, run_id: uuid.UUID, **values: Any) -> bool:
        return await self.change(org, run_id, lease_owner=None, lease_until=None, **values)

    async def event(self, org: uuid.UUID, run_id: uuid.UUID, step: str, detail: str) -> None:
        async with self.db.tenant(org) as s:
            s.add(RunEvent(org_id=org, run_id=run_id, step=step, detail=detail[:1000]))

    async def audit(self, org: uuid.UUID, run_id: uuid.UUID, action: str, **detail: Any) -> None:
        async with self.db.tenant(org) as s:
            s.add(
                Audit(org_id=org, run_id=run_id, actor="agentic-qa", action=action, detail=detail)
            )

    async def budget_left(self, org: uuid.UUID) -> int:
        async with self.db.tenant(org) as s:
            settings = await s.get_one(Org, org)
            start = now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            used = await s.scalar(
                select(func.coalesce(func.sum(Run.input_tokens + Run.output_tokens), 0)).where(
                    Run.created_at >= start
                )
            )
            return settings.monthly_token_budget - int(used or 0)

    async def secrets(self, org: uuid.UUID, workspace: uuid.UUID) -> dict[str, str]:
        """Decrypted just before use; kept only in this process's memory."""
        async with self.db.tenant(org) as s:
            rows = list(await s.scalars(select(Secret).where(Secret.workspace_id == workspace)))
        return {r.name: await self.aws.decrypt(org, workspace, r.name, r.ciphertext) for r in rows}

    async def uploads(self, org: uuid.UUID, ids: list[uuid.UUID]) -> list[Upload]:
        async with self.db.tenant(org) as s:
            found = {u.id: u for u in await s.scalars(select(Upload).where(Upload.id.in_(ids)))}
        return [found[i] for i in ids if i in found]

    async def has_knowledge(self, org: uuid.UUID, workspace: uuid.UUID) -> bool:
        async with self.db.tenant(org) as s:
            query = select(Upload.id).where(
                Upload.workspace_id == workspace,
                Upload.purpose == "knowledge",
                Upload.status == "ready",
            )
            return await s.scalar(query.limit(1)) is not None

    async def reviewers(self, org: uuid.UUID, *, testers: bool) -> list[str]:
        roles = ["reviewer", "admin", *(["tester"] if testers else [])]
        async with self.db.tenant(org) as s:
            query = select(Member.email).where(
                Member.role.in_(roles), or_(Member.user_id.is_not(None))
            )
            return list(await s.scalars(query))


def usage_of(answer: Mapping[str, Any] | None) -> Used:
    found = answer or {}
    read, written = cache_tokens(found)
    return (
        int(found.get("input_tokens", 0)),
        int(found.get("output_tokens", 0)),
        read or 0,
        written or 0,
    )
