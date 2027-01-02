"""Every account of the app, for super admins. Anyone else gets a 404."""

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from sqlalchemy import func, select

from agentic_qa_server.api.auth import S, SuperAdmin
from agentic_qa_server.db.models import User
from agentic_qa_server.schemas import Model

router = APIRouter()


class Change(Model):
    enabled: bool


@router.get("/accounts")
async def accounts(s: S, _: SuperAdmin) -> list[dict[str, Any]]:
    """Disabled ones first: they wait for someone. Then the newest."""
    columns = (User.id, User.email, User.name, User.enabled, User.super_admin, User.created_at)
    async with s.db.anyone() as session:
        query = select(*columns).order_by(User.enabled, User.created_at.desc())
        return [dict(row._mapping) for row in await session.execute(query)]


@router.put("/accounts/{account_id}", status_code=204)
async def change(account_id: uuid.UUID, body: Change, s: S, who: SuperAdmin) -> None:
    async with s.db.anyone() as session:
        # the database checks the super admin again, and writes down who did it (versions/0004)
        changed = await session.scalar(
            select(func.app.set_account_enabled(who.id, account_id, body.enabled))
        )
        known = changed or await session.scalar(select(User.id).where(User.id == account_id))
    if not known:
        raise HTTPException(404, "not found")
    if not changed:
        raise HTTPException(409, "A super admin's account can't be changed here.")
