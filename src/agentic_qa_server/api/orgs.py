"""Organisations, members, the audit log, export and deletion."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException
from pydantic import Field, StringConstraints
from sqlalchemy import delete, func, select

from agentic_qa_server.api.auth import Admin, Me, S, Viewer, accept_invites
from agentic_qa_server.api.common import audit, tokens_this_month
from agentic_qa_server.api.workspaces import new_workspace
from agentic_qa_server.db.models import Audit, Member, Org, Run, RunEvent, Secret, Upload, Workspace
from agentic_qa_server.schemas import Logo, Model, Name, Role, WorkspaceConfig

router = APIRouter()
Email = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, to_lower=True, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    ),
]


class NewOrg(Model):
    name: Name


class OrgSettings(Model):
    name: Name
    monthly_token_budget: int = Field(ge=0, le=1_000_000_000)
    max_active_runs: int = Field(ge=1, le=10)
    retention_days: int = Field(ge=1, le=365)


class Invite(Model):
    email: Email
    role: Role


class RoleChange(Model):
    role: Role


class Confirm(Model):
    name: str  # the organisation's name, typed by the person


@router.get("/me")
async def me(s: S, who: Me) -> dict[str, Any]:
    await accept_invites(s, who)
    async with s.db.person(who.id) as session:
        rows = await session.execute(
            select(Org.id, Org.name, Member.role)
            .join(Member, Member.org_id == Org.id)
            .where(Member.user_id == who.id)
            .order_by(Org.name)
        )
        orgs = [{"id": r.id, "name": r.name, "role": r.role} for r in rows]
    return {
        "email": who.email,
        "name": who.name,
        "super_admin": who.super_admin,
        "runs_available": s.settings.worker_available,
        "orgs": orgs,
    }


@router.post("/orgs", status_code=201)
async def create_org(body: NewOrg, s: S, who: Me) -> dict[str, Any]:
    org_id = uuid.uuid4()
    async with s.db.tenant(org_id) as session:
        session.add(Org(id=org_id, name=body.name))
        await session.flush()
        session.add(Member(org_id=org_id, user_id=who.id, email=who.email, role="admin"))
        workspace = new_workspace(org_id, "My application", WorkspaceConfig())
        session.add(workspace)
        session.add(Audit(org_id=org_id, actor=who.email, action="org.created"))
    return {"id": org_id, "workspace_id": workspace.id}


@router.get("/orgs/{org_id}")
async def org(a: Viewer) -> dict[str, Any]:
    found = await a.db.get_one(Org, a.org_id)
    return {
        "id": found.id,
        "name": found.name,
        "role": a.role,
        "monthly_token_budget": found.monthly_token_budget,
        "tokens_this_month": await tokens_this_month(a.db),
        "max_active_runs": found.max_active_runs,
        "retention_days": found.retention_days,
    }


@router.put("/orgs/{org_id}")
async def change_org(body: OrgSettings, a: Admin) -> None:
    found = await a.db.get_one(Org, a.org_id)
    for key, value in body.model_dump().items():
        setattr(found, key, value)
    audit(a, "org.changed", **body.model_dump())


@router.get("/orgs/{org_id}/logo")
async def logo(a: Viewer) -> dict[str, str | None]:
    return {"logo": await a.db.scalar(select(Org.logo).where(Org.id == a.org_id))}


@router.put("/orgs/{org_id}/logo", status_code=204)
async def set_logo(body: Logo, a: Admin) -> None:
    (await a.db.get_one(Org, a.org_id)).logo = body.logo
    audit(a, "org.logo_changed")


@router.delete("/orgs/{org_id}/logo", status_code=204)
async def remove_logo(a: Admin) -> None:
    (await a.db.get_one(Org, a.org_id)).logo = None
    audit(a, "org.logo_removed")


@router.get("/orgs/{org_id}/members")
async def members(a: Viewer) -> list[dict[str, Any]]:
    rows = await a.db.scalars(select(Member).order_by(Member.email))
    return [
        {"id": m.id, "email": m.email, "role": m.role, "joined": m.user_id is not None}
        for m in rows
    ]


@router.post("/orgs/{org_id}/members", status_code=201)
async def invite(body: Invite, a: Admin) -> None:
    if await a.db.scalar(select(Member.id).where(func.lower(Member.email) == body.email)):
        raise HTTPException(409, "this person is already a member")
    a.db.add(Member(org_id=a.org_id, email=body.email, role=body.role))
    audit(a, "member.invited", email=body.email, role=body.role)


async def _member(a: Admin, member_id: uuid.UUID, *, stays_admin: bool) -> Member:
    # every admin row is locked, so two admins can't remove each other at the same time
    admins = list(
        await a.db.scalars(select(Member).where(Member.role == "admin").with_for_update())
    )
    found = await a.db.get(Member, member_id)
    if found is None:
        raise HTTPException(404, "not found")
    others = [m for m in admins if m.id != member_id and m.user_id is not None]
    if found.role == "admin" and not stays_admin and not others:
        raise HTTPException(409, "an organisation needs at least one admin")
    return found


@router.put("/orgs/{org_id}/members/{member_id}")
async def change_role(member_id: uuid.UUID, body: RoleChange, a: Admin) -> None:
    found = await _member(a, member_id, stays_admin=body.role == "admin")
    found.role = body.role
    audit(a, "member.role", email=found.email, role=body.role)


@router.delete("/orgs/{org_id}/members/{member_id}", status_code=204)
async def remove_member(member_id: uuid.UUID, a: Admin) -> None:
    found = await _member(a, member_id, stays_admin=False)
    await a.db.delete(found)
    audit(a, "member.removed", email=found.email)


@router.get("/orgs/{org_id}/audit")
async def audit_log(a: Admin, before: int | None = None) -> list[dict[str, Any]]:
    query = select(Audit).order_by(Audit.id.desc()).limit(100)
    rows = await a.db.scalars(query.where(Audit.id < before) if before else query)
    return [
        {
            "id": r.id,
            "at": r.at,
            "actor": r.actor,
            "action": r.action,
            "run_id": r.run_id,
            "detail": r.detail,
            "content_hash": r.content_hash,
        }
        for r in rows
    ]


@router.get("/orgs/{org_id}/export")
async def export(a: Admin, s: S) -> dict[str, Any]:
    """Everything stored about the organisation. Secrets: only their names. Files: links."""
    out: dict[str, Any] = {}
    for table in (Org, Member, Workspace, Upload, Run, RunEvent, Audit):
        rows = await a.db.scalars(select(table))
        out[table.__tablename__] = [
            {c.key: getattr(r, c.key) for c in table.__table__.columns if c.key != "proof_token"}
            for r in rows
        ]
    names = await a.db.execute(select(Secret.workspace_id, Secret.name, Secret.set_at))
    out["secrets"] = [dict(r._mapping) for r in names]
    for upload in out["uploads"]:
        upload["download"] = s.aws.download_link(upload["key"], "file")
    counts: dict[str, Any] = {t: len(out[t]) for t in ("members", "workspaces", "uploads", "runs")}
    audit(a, "org.exported", **counts, secret_names=len(out["secrets"]))
    return out


@router.post("/orgs/{org_id}/delete", status_code=202)
async def delete_org(body: Confirm, a: Admin, s: S) -> None:
    """At once: rows (with settings, secrets, runs) and files. The worker then removes the
    search indexes and the runs' saved states."""
    found = await a.db.get_one(Org, a.org_id)
    if body.name != found.name:
        raise HTTPException(422, "type the organisation's name to confirm")
    active = ("queued", "running")
    if await a.db.scalar(select(Run.id).where(Run.status.in_(active)).limit(1)):
        raise HTTPException(409, "cancel the active runs first")
    workspaces = list(await a.db.scalars(select(Workspace.id)))
    runs = list(await a.db.scalars(select(Run.id)))
    message = {
        "kind": "purge",
        "org": str(a.org_id),
        "workspaces": [str(w) for w in workspaces],
        "runs": [str(r) for r in runs],
    }
    await s.aws.send(s.settings.ingest_queue, message)
    await a.db.execute(delete(Org).where(Org.id == a.org_id))
