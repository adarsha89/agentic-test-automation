"""Story files and app knowledge. Files go from the browser straight to S3; this API never
opens one. The worker checks and parses them, in a limited process."""

import uuid
from pathlib import PurePosixPath
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import Field
from sqlalchemy import func, select

from agentic_qa_server.api.auth import Access, S, Tester, Viewer
from agentic_qa_server.api.common import audit, need_worker, workspace_of
from agentic_qa_server.aws import prefix
from agentic_qa_server.db.models import Upload
from agentic_qa_server.schemas import MAX_KNOWLEDGE_FILES, UPLOAD_LIMITS, Model

router = APIRouter(prefix="/orgs/{org_id}/workspaces/{workspace_id}/uploads")


class NewUpload(Model):
    purpose: Literal["story", "knowledge"]
    name: str = Field(min_length=1, max_length=200, pattern=r"^[^/\\\x00-\x1f\x7f]+$")
    replaces: uuid.UUID | None = None  # knowledge: the file this one is a new version of


async def _upload(a: Access, workspace_id: uuid.UUID, upload_id: uuid.UUID) -> Upload:
    found = await a.db.scalar(
        select(Upload)
        .where(Upload.id == upload_id, Upload.workspace_id == workspace_id)
        .with_for_update()
    )
    if found is None:
        raise HTTPException(404, "not found")
    if found.purpose == "knowledge":
        a.need("admin")
    return found


@router.get("")
async def uploads(workspace_id: uuid.UUID, a: Viewer) -> list[dict[str, Any]]:
    await workspace_of(a, workspace_id)
    rows = await a.db.scalars(
        select(Upload)
        .where(
            Upload.workspace_id == workspace_id,
            Upload.purpose == "knowledge",
            Upload.status.not_in(["new", "deleting"]),
        )
        .order_by(Upload.name)
    )
    return [
        {
            "id": u.id,
            "name": u.name,
            "size": u.size,
            "status": u.status,
            "error": u.error,
            "chunks": u.chunks,
            "created_at": u.created_at,
        }
        for u in rows
    ]


@router.post("", status_code=201)
async def create(workspace_id: uuid.UUID, body: NewUpload, a: Tester, s: S) -> dict[str, Any]:
    w = await workspace_of(a, workspace_id)
    types, max_bytes = UPLOAD_LIMITS[body.purpose]
    suffix = PurePosixPath(body.name).suffix.lower()
    if suffix not in types:
        raise HTTPException(422, f"use one of these file types: {', '.join(sorted(types))}")
    if body.purpose == "knowledge":
        a.need("admin")
        need_worker(s.settings)
        count = select(func.count(Upload.id)).where(
            Upload.workspace_id == w.id, Upload.purpose == "knowledge"
        )
        if int(await a.db.scalar(count) or 0) >= MAX_KNOWLEDGE_FILES:
            raise HTTPException(409, f"a workspace can have {MAX_KNOWLEDGE_FILES} knowledge files")
        if body.replaces is not None:
            await _upload(a, w.id, body.replaces)
    upload_id = uuid.uuid4()
    key = f"{prefix(a.org_id, w.id)}{body.purpose}/{upload_id}{suffix}"  # never the file's name
    a.db.add(
        Upload(
            id=upload_id,
            org_id=a.org_id,
            workspace_id=w.id,
            purpose=body.purpose,
            name=body.name,
            key=key,
            created_by=a.me.email,
        )
    )
    return {"id": upload_id, "post": s.aws.upload_link(key, max_bytes), "max_bytes": max_bytes}


class Done(Model):
    replaces: uuid.UUID | None = None


@router.post("/{upload_id}/done", status_code=202)
async def done(workspace_id: uuid.UUID, upload_id: uuid.UUID, body: Done, a: Tester, s: S) -> None:
    u = await _upload(a, workspace_id, upload_id)
    if u.status != "new":
        return  # a second click
    size = await s.aws.size(u.key)
    if size is None:
        raise HTTPException(409, "the file has not arrived: upload it again")
    if not 0 < size <= UPLOAD_LIMITS[u.purpose][1]:
        raise HTTPException(422, "the file is empty or too large")
    u.size = size
    if u.purpose == "story":
        u.status = "ready"
        return
    u.status = "waiting"
    if body.replaces is not None and body.replaces != u.id:
        old = await _upload(a, workspace_id, body.replaces)
        old.status = "deleting"
    audit(a, "knowledge.added", upload=str(u.id))
    await s.aws.send(
        s.settings.ingest_queue,
        {"kind": "ingest", "org": str(a.org_id), "workspace": str(workspace_id)},
    )


@router.delete("/{upload_id}", status_code=202)
async def remove(workspace_id: uuid.UUID, upload_id: uuid.UUID, a: Tester, s: S) -> None:
    """Out of every later search as soon as the worker has synced the index."""
    u = await _upload(a, workspace_id, upload_id)
    if u.purpose == "story":
        raise HTTPException(409, "a story file is kept with its run")
    u.status = "deleting"
    audit(a, "knowledge.deleted", upload=str(u.id))
    await s.aws.send(
        s.settings.ingest_queue,
        {"kind": "ingest", "org": str(a.org_id), "workspace": str(workspace_id)},
    )
