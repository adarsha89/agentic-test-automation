"""A workspace's settings, its secrets (write-only) and its connection tests."""

import secrets as random
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException
from pydantic import SecretStr, StringConstraints
from sqlalchemy import delete, func, select

from agentic_qa_server.api.auth import Access, Admin, S, Viewer
from agentic_qa_server.api.common import audit, need_worker, workspace_of
from agentic_qa_server.db.models import Secret, Workspace, now
from agentic_qa_server.schemas import CONNECTION, Model, Name, WorkspaceConfig

router = APIRouter(prefix="/orgs/{org_id}/workspaces")


class NewWorkspace(Model):
    name: Name


class Change(Model):
    name: Name
    version: int  # the one the person was editing
    config: WorkspaceConfig


class SecretValue(Model):
    value: Annotated[SecretStr, StringConstraints(min_length=1, max_length=4000)]


def new_workspace(org_id: uuid.UUID, name: str, config: WorkspaceConfig) -> Workspace:
    return Workspace(
        id=uuid.uuid4(),
        org_id=org_id,
        name=name,
        config=config.model_dump(mode="json"),
        proof_token=random.token_hex(16),
    )


@router.get("")
async def workspaces(a: Viewer) -> list[dict[str, Any]]:
    rows = await a.db.scalars(select(Workspace).order_by(Workspace.created_at))
    return [{"id": w.id, "name": w.name} for w in rows]


@router.post("", status_code=201)
async def create(body: NewWorkspace, a: Admin) -> dict[str, Any]:
    if int(await a.db.scalar(select(func.count(Workspace.id))) or 0) >= 20:
        raise HTTPException(409, "an organisation can have 20 workspaces")
    workspace = new_workspace(a.org_id, body.name, WorkspaceConfig())
    a.db.add(workspace)
    audit(a, "workspace.created", workspace=str(workspace.id))
    return {"id": workspace.id}


async def _secrets(a: Access, workspace_id: uuid.UUID) -> dict[str, Any]:
    rows = await a.db.execute(
        select(Secret.name, Secret.set_at, Secret.set_by).where(Secret.workspace_id == workspace_id)
    )
    return {r.name: {"set_at": r.set_at, "set_by": r.set_by} for r in rows}


@router.get("/{workspace_id}")
async def workspace(workspace_id: uuid.UUID, a: Viewer, s: S) -> dict[str, Any]:
    w = await workspace_of(a, workspace_id)
    return {
        "id": w.id,
        "name": w.name,
        "version": w.version,
        "config": w.config,
        "secrets": await _secrets(a, w.id),  # "set" and the date, never a value
        "checks": w.checks,
        "proof": {"token": w.proof_token, "required": s.settings.require_domain_proof},
        "github": {"available": s.settings.github_configured},
        "sample": {"repository": s.settings.sample_repository},
        "app_map": {"used": s.settings.explores_per_scenario},
        "max_scenarios": s.settings.max_scenarios,
        "default_scenarios": min(s.settings.default_scenarios, s.settings.max_scenarios),
    }


@router.put("/{workspace_id}")
async def change(workspace_id: uuid.UUID, body: Change, a: Admin) -> dict[str, int]:
    w = await workspace_of(a, workspace_id, lock=True)
    if body.version != w.version:
        raise HTTPException(409, "someone else changed these settings: reload the page")
    old = WorkspaceConfig.model_validate(w.config)
    new = body.config
    if new.repository is not None:
        # An installation is only ever set by GitHub's own callback. Taken from a request, any
        # customer could name another customer's installation and reach that repository.
        kept = old.repository
        same = kept is not None and kept.full_name == new.repository.full_name
        installation = kept.installation_id if kept and same else None
        repository = new.repository.model_copy(update={"installation_id": installation})
        new = new.model_copy(update={"repository": repository})

    def part(config: WorkspaceConfig, connection: str) -> object:
        if connection.startswith("chroma."):
            return next((c for c in config.chroma if f"chroma.{c.name}" == connection), None)
        return getattr(config, connection)

    # a changed connection must be tested again before a run may use it
    w.checks = {k: v for k, v in w.checks.items() if part(old, k) == part(new, k)}
    stale = {n for n in old.secret_names() if n not in new.secret_names()}
    # a secret never follows its connection to another address
    moved = {
        n for n in old.secret_names() & new.secret_names() if _address(old, n) != _address(new, n)
    }
    if stale | moved:
        await a.db.execute(
            delete(Secret).where(Secret.workspace_id == w.id, Secret.name.in_(stale | moved))
        )
    w.name, w.config, w.version = body.name, new.model_dump(mode="json"), w.version + 1
    audit(a, "workspace.changed", workspace=str(w.id), version=w.version)
    return {"version": w.version}


def _address(config: WorkspaceConfig, secret: str) -> object:
    """Where a stored secret is sent. If it changes, the secret must be typed again: otherwise
    any admin could read a token by pointing its connection at their own server."""
    kind, _, name = secret.partition(".")
    if kind == "target":
        return config.target.base_url, config.target.allowed_origins
    if kind == "chroma":
        return next((c.host, c.port, c.ssl) for c in config.chroma if c.name == name)
    found = getattr(config, kind)
    return (found.url, found.email) if found else None


@router.put("/{workspace_id}/secrets/{name}", status_code=204)
async def set_secret(workspace_id: uuid.UUID, name: str, body: SecretValue, a: Admin, s: S) -> None:
    w = await workspace_of(a, workspace_id, lock=True)
    if name not in WorkspaceConfig.model_validate(w.config).secret_names():
        raise HTTPException(422, "save the connection this secret belongs to first")
    value = body.value.get_secret_value()
    blob = await s.aws.encrypt(a.org_id, w.id, name, value)
    await a.db.execute(delete(Secret).where(Secret.workspace_id == w.id, Secret.name == name))
    a.db.add(
        Secret(
            org_id=a.org_id,
            workspace_id=w.id,
            name=name,
            ciphertext=blob,
            set_at=now(),
            set_by=a.me.email,
        )
    )
    connection = name.split(".")[0] if name.startswith("target.") else name
    w.checks = {k: v for k, v in w.checks.items() if k != connection}
    audit(a, "secret.set", workspace=str(w.id), name=name)


@router.post("/{workspace_id}/checks/{connection}", status_code=202)
async def check(workspace_id: uuid.UUID, connection: str, a: Admin, s: S) -> None:
    """The worker tests it: only the worker can read secrets. The result appears in `checks`."""
    need_worker(s.settings)
    w = await workspace_of(a, workspace_id, lock=True)
    if not CONNECTION.fullmatch(connection):
        raise HTTPException(404, "not found")
    w.checks = {**w.checks, connection: {"status": "testing", "message": "", "at": None}}
    message = {
        "kind": "check",
        "org": str(a.org_id),
        "workspace": str(w.id),
        "connection": connection,
        "version": w.version,
    }
    await s.aws.send(s.settings.ingest_queue, message)
