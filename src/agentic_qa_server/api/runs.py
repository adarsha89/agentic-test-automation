"""Start, follow, answer and cancel runs."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from agentic_qa.cost import cost_usd
from agentic_qa_server.api.auth import Me, S, Services, Tester, Viewer, role_in
from agentic_qa_server.api.common import audit, need_worker, run_of, tokens_this_month, workspace_of
from agentic_qa_server.aws import prefix
from agentic_qa_server.db.models import Org, Run, RunEvent, Upload, now
from agentic_qa_server.schemas import Decision, NewRun, WorkspaceConfig

router = APIRouter(prefix="/orgs/{org_id}")
ACTIVE = ("queued", "running", "waiting")
ENDED = ("done", "failed", "cancelled", "rejected", "needs_clarification")


def needed_connections(body: NewRun, config: WorkspaceConfig) -> list[str]:
    """What this run uses; each must have passed its test."""
    if body.dry_run:
        return []
    needed = ["target"]
    if body.mode == "create":
        needed += [f"chroma.{c.name}" for c in config.chroma]
    if body.jira or body.file_bugs:
        needed.append("jira")
    if body.confluence:
        needed.append("confluence")
    if body.use_repository or body.mode == "repo_tests":
        needed.append("repository")
    return needed


LABELS = {
    "target": "the application under test",
    "jira": "Jira",
    "confluence": "Confluence",
    "repository": "the repository",
}


async def send_run(s: Services, org_id: uuid.UUID, run_id: uuid.UUID) -> None:
    await s.aws.send(s.settings.runs_queue, {"org": str(org_id), "run": str(run_id)})


@router.post("/workspaces/{workspace_id}/runs", status_code=201)
async def start(workspace_id: uuid.UUID, body: NewRun, a: Tester, s: S) -> dict[str, Any]:
    need_worker(s.settings)
    w = await workspace_of(a, workspace_id)
    config = WorkspaceConfig.model_validate(w.config)
    for connection in needed_connections(body, config):
        if w.checks.get(connection, {}).get("status") != "ok":
            what = LABELS.get(connection, f"the knowledge server {connection[7:]}")
            raise HTTPException(409, f"set up and test {what} in Settings first")
    if body.open_pull_request and not (config.repository and config.repository.installation_id):
        raise HTTPException(409, "install the GitHub App on the repository to open pull requests")
    most = s.settings.max_scenarios
    if body.max_scenarios is not None and body.max_scenarios > most:
        raise HTTPException(422, f"at most {most} test cases per run are allowed")
    org = await a.db.get_one(Org, a.org_id, with_for_update=True)  # one start at a time
    if await tokens_this_month(a.db) >= org.monthly_token_budget:
        raise HTTPException(409, "this month's token budget is used up: an admin can raise it")
    waiting = await a.db.scalars(select(Run.id).where(Run.status == "queued").limit(20))
    if len(list(waiting)) >= 20:
        raise HTTPException(409, "20 runs are already waiting")
    if body.uploads:
        found = await a.db.scalars(
            select(Upload.id).where(
                Upload.id.in_(body.uploads),
                Upload.workspace_id == w.id,
                Upload.purpose == "story",
                Upload.status == "ready",
            )
        )
        if set(found) != set(body.uploads):
            raise HTTPException(422, "a story file is missing: upload it again")
    if body.source_run is not None:
        source = await run_of(a, body.source_run)
        if source.request.get("dry_run"):
            raise HTTPException(409, "a dry run has only sample tests; choose another run")
        if source.workspace_id != w.id or not (source.outcome or {}).get("tests"):
            raise HTTPException(422, "that run has no tests to run again")
    title = (
        body.title or body.jira or body.story.strip().splitlines()[0][:80]
        if (body.title or body.jira or body.story.strip())
        else {"create": "New tests", "rerun": "Tests again", "repo_tests": "Repository tests"}[
            body.mode
        ]
    )
    run = Run(
        id=uuid.uuid4(),
        org_id=a.org_id,
        workspace_id=w.id,
        mode=body.mode,
        title=title,
        request=body.model_dump(mode="json"),
        frozen={"config": w.config, "version": w.version},  # H4
        created_by=a.me.email,
    )
    a.db.add(run)
    audit(a, "run.started", run_id=run.id, mode=body.mode)
    await a.db.flush()
    await a.db.commit()  # the worker must find the row when the message arrives
    await send_run(s, a.org_id, run.id)
    return {"id": run.id}


def summary(run: Run) -> dict[str, Any]:
    return {
        "id": run.id,
        "title": run.title,
        "mode": run.mode,
        "status": run.status,
        "step": run.step,
        "waiting_for": (run.question or {}).get("kind"),
        "created_by": run.created_by,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
        "tokens": run.input_tokens + run.output_tokens,
        "result": (run.outcome or {}).get("summary"),
        "dry_run": bool(run.request.get("dry_run")),
    }


@router.get("/workspaces/{workspace_id}/runs")
async def runs(workspace_id: uuid.UUID, a: Viewer) -> list[dict[str, Any]]:
    await workspace_of(a, workspace_id)
    rows = await a.db.scalars(
        select(Run)
        .where(Run.workspace_id == workspace_id)
        .order_by(Run.created_at.desc())
        .limit(100)
    )
    return [summary(r) for r in rows]


@router.get("/waiting")
async def waiting_for_me(a: Viewer) -> list[dict[str, Any]]:
    """The notifications of the whole organisation: runs that need a person."""
    rows = await a.db.scalars(
        select(Run).where(Run.status == "waiting").order_by(Run.created_at).limit(50)
    )
    return [{**summary(r), "workspace_id": r.workspace_id} for r in rows]


@router.get("/runs/{run_id}")
async def run(run_id: uuid.UUID, a: Viewer, s: S) -> dict[str, Any]:
    r = await run_of(a, run_id)
    # The message was lost, or the worker died: anyone looking at the run sends it again. A
    # second message is harmless, a run has one worker at a time (its lease).
    quiet = r.lease_until is None or r.lease_until < now() - timedelta(minutes=2)
    old = r.created_at < now() - timedelta(minutes=2)
    if r.status in ("queued", "running") and quiet and old:
        await send_run(s, a.org_id, r.id)
    files = []
    for file in (r.outcome or {}).get("files", []):
        key = f"{prefix(a.org_id, r.workspace_id)}runs/{r.id}/results/{file['path']}"
        files.append({**file, "url": s.aws.download_link(key, file["path"].rsplit("/", 1)[-1])})
    return {
        **summary(r),
        "workspace_id": r.workspace_id,
        "request": r.request,
        "question": r.question if r.status == "waiting" else None,
        "question_id": r.question_id if r.status == "waiting" else None,
        "content_hash": r.question_hash if r.status == "waiting" else None,
        "error": r.error,
        "outcome": {k: v for k, v in (r.outcome or {}).items() if k != "files"},
        "files": files,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "cost_usd": round(
            cost_usd(
                s.settings,
                tokens_in=r.input_tokens,
                tokens_out=r.output_tokens,
                cache_read=r.cache_read_tokens,
                cache_written=r.cache_write_tokens,
            ),
            4,
        ),
        "can_answer": r.status == "waiting" and _may_answer(a.role, r.question or {}),
    }


def _may_answer(role: str, question: dict[str, Any]) -> bool:
    if question.get("kind") == "clarify_requirement":
        return role in ("tester", "reviewer", "admin")
    return role in ("reviewer", "admin")


@router.post("/runs/{run_id}/decision", status_code=202)
async def decide(run_id: uuid.UUID, body: Decision, a: Tester, s: S) -> None:
    """Single use: the row is locked, and the answer must be for the question that is open NOW
    and for exactly the content that was on the person's screen."""
    r = await run_of(a, run_id, lock=True)
    if r.status != "waiting" or r.question is None:
        raise HTTPException(409, "this was already answered")
    if body.question_id != r.question_id or body.content_hash != r.question_hash:
        raise HTTPException(409, "this changed while you were looking: reload and review again")
    question = r.question["kind"]
    if not _may_answer(a.role, r.question):
        a.need("reviewer")
    if question == "clarify_requirement":
        if not body.answer:
            raise HTTPException(422, "type an answer")
        answer: dict[str, Any] = {"answer": body.answer, "reviewer": a.me.email}
    elif body.file_bugs:
        answer = _bugs_answer(r, body, a.me.email)
    elif body.try_healing:
        if question != "review_failures" or body.approved or body.request_changes:
            raise HTTPException(422, "a repair can be tried only when reviewing a failed run")
        if not r.question.get("healable"):
            raise HTTPException(409, "no repair can be tried for these failures")
        answer = {
            "approved": False,
            "try_healing": True,
            "reviewer": a.me.email,
            "comment": body.comment,
        }
    elif body.request_changes:
        if question not in ("approve_change_plan", "approve_scripts", "review_failures"):
            raise HTTPException(
                422,
                "changes can be requested only when reviewing the change plan, the tests or a "
                "failed run",
            )
        if int(r.question.get("changes_left") or 0) <= 0:
            raise HTTPException(409, "no change requests left: decide without one")
        if not body.comment.strip():
            raise HTTPException(422, "say in the comment what to change")
        answer = {
            "approved": False,
            "change_requested": True,
            "reviewer": a.me.email,
            "comment": body.comment.strip(),
        }
    else:
        if body.approved is None:
            raise HTTPException(422, "approve or reject")
        answer = {"approved": body.approved, "reviewer": a.me.email, "comment": body.comment}
    r.answer = {"question_id": r.question_id, "content_hash": r.question_hash, "value": answer}
    r.status, r.question, r.question_id, r.question_hash = "queued", None, None, None
    audit(
        a,
        "run.answered"
        if question == "clarify_requirement"
        else "run.bugs_approved"
        if body.file_bugs
        else "run.repair_requested"
        if body.try_healing
        else "run.changes_requested"
        if body.request_changes
        else "run.decided",
        run_id=r.id,
        content_hash=body.content_hash,
        question=question,
        approved=body.approved,
        comment=body.comment,
        **({"bugs": [b.scenario_ids for b in body.file_bugs]} if body.file_bugs else {}),
    )
    await a.db.commit()
    await send_run(s, a.org_id, run_id)


def _bugs_answer(r: Run, body: Decision, reviewer: str) -> dict[str, Any]:
    """The "File these as bugs" dialog at "Review the tests": only for a run that files bugs,
    and only for the mismatches on the screen that have no bug yet."""
    question = r.question or {}
    if question.get("kind") != "approve_scripts":
        raise HTTPException(422, "bugs can be filed here only when reviewing the tests")
    if not r.request.get("file_bugs") or r.request.get("dry_run"):
        raise HTTPException(409, "this run files no bugs: start one with “File bugs” on")
    shown = {m.get("scenario_id") for m in question.get("mismatches") or []}
    filed = {
        i
        for b in question.get("filed_bugs") or []
        for i in b.get("scenario_ids") or [b.get("scenario_id")]
    }
    asked = [i for b in body.file_bugs for i in b.scenario_ids]
    if len(set(asked)) != len(asked) or not set(asked) <= shown - filed:
        raise HTTPException(422, "file each mismatch shown that has no bug yet in one bug only")
    if any(not b.summary.strip() or not b.description.strip() for b in body.file_bugs):
        raise HTTPException(422, "give each bug a summary and a description")
    bugs = [
        {
            "scenario_ids": b.scenario_ids,
            "summary": b.summary.strip(),
            "description": b.description,
        }
        for b in body.file_bugs
    ]
    return {"approved": False, "reviewer": reviewer, "comment": body.comment, "file_bugs": bugs}


@router.post("/runs/{run_id}/cancel", status_code=202)
async def cancel(run_id: uuid.UUID, a: Tester) -> None:
    r = await run_of(a, run_id, lock=True)
    if r.status in ENDED:
        return
    r.cancel_requested = True
    if r.status != "running":  # nobody is working on it
        r.status, r.finished_at, r.question = "cancelled", now(), None
    audit(a, "run.cancelled", run_id=r.id)


@router.get("/runs/{run_id}/events")
async def events(
    org_id: uuid.UUID, run_id: uuid.UUID, request: Request, s: S, me: Me, after: int = 0
) -> StreamingResponse:
    """Live timeline (server-sent events). Each look at the database is its own short
    transaction, and the membership is checked again every minute."""
    await role_in(s, me, org_id)
    async with s.db.tenant(org_id) as session:
        if await session.scalar(select(Run.id).where(Run.id == run_id)) is None:
            raise HTTPException(404, "not found")

    async def stream() -> AsyncIterator[str]:
        last, seen = after, ""
        for tick in range(3600):
            if await request.is_disconnected():
                return
            if tick and tick % 60 == 0:
                try:
                    await role_in(s, me, org_id)
                except HTTPException:
                    return
            async with s.db.tenant(org_id) as session:
                rows = await session.scalars(
                    select(RunEvent)
                    .where(RunEvent.run_id == run_id, RunEvent.id > last)
                    .order_by(RunEvent.id)
                    .limit(200)
                )
                found = [
                    {"id": e.id, "at": e.at.isoformat(), "step": e.step, "detail": e.detail}
                    for e in rows
                ]
                r = await session.get(Run, run_id)
            if r is None:
                return
            for event in found:
                last = int(str(event["id"]))
                yield f"id: {last}\nevent: step\ndata: {json.dumps(event)}\n\n"
            state = f"{r.status}|{r.step}|{r.question_id}|{r.input_tokens + r.output_tokens}"
            if state != seen:
                seen = state
                yield f"event: state\ndata: {json.dumps({'status': r.status, 'step': r.step})}\n\n"
            elif tick % 15 == 0:
                yield ": still here\n\n"
            if r.status in ENDED:
                yield "event: end\ndata: {}\n\n"
                return
            await asyncio.sleep(1)

    headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)
