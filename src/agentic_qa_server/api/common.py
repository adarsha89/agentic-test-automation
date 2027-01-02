"""Shared by the routes: lookups that answer 404, the audit log, the current usage."""

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from agentic_qa_server.api.auth import Access
from agentic_qa_server.db.models import Audit, Run, Workspace
from agentic_qa_server.settings import ServerSettings


async def workspace_of(a: Access, workspace_id: uuid.UUID, *, lock: bool = False) -> Workspace:
    query = select(Workspace).where(Workspace.id == workspace_id)
    found = await a.db.scalar(query.with_for_update() if lock else query)
    if found is None:  # also when it belongs to someone else: row-level security hides it
        raise HTTPException(404, "not found")
    return found


async def run_of(a: Access, run_id: uuid.UUID, *, lock: bool = False) -> Run:
    query = select(Run).where(Run.id == run_id)
    found = await a.db.scalar(query.with_for_update() if lock else query)
    if found is None:
        raise HTTPException(404, "not found")
    return found


def audit(
    a: Access,
    action: str,
    *,
    run_id: uuid.UUID | None = None,
    content_hash: str | None = None,
    **detail: Any,
) -> None:
    """Never put a secret or customer content into detail."""
    a.db.add(
        Audit(
            org_id=a.org_id,
            run_id=run_id,
            actor=a.me.email,
            action=action,
            detail=detail,
            content_hash=content_hash,
        )
    )


async def tokens_this_month(session: AsyncSession) -> int:
    start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    total = await session.scalar(
        select(func.coalesce(func.sum(Run.input_tokens + Run.output_tokens), 0)).where(
            Run.created_at >= start
        )
    )
    return int(total or 0)


def need_worker(settings: ServerSettings) -> None:
    if not settings.worker_available:
        raise HTTPException(409, "Test runs are switched off for now. Please try again later.")
