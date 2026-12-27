"""The GitHub App: install it on ONE repository of a workspace, or create that repository."""

import asyncio
import hmac
import secrets
import uuid
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, Cookie, HTTPException, Response
from fastapi.responses import RedirectResponse
from pydantic import StringConstraints
from sqlalchemy import select

from agentic_qa_server.api.auth import Access, Admin, S, Services
from agentic_qa_server.api.common import audit, workspace_of
from agentic_qa_server.connections.github import (
    GitHub,
    GitHubError,
    NotInstalled,
    read_state,
    sign_state,
)
from agentic_qa_server.db.models import Audit, Workspace, now
from agentic_qa_server.schemas import Model, Repository, WorkspaceConfig

router = APIRouter()
COOKIE = "aqa_github"


class NewRepository(Model):
    # the account is always named: a guess could create it in the wrong one
    full_name: Annotated[
        str, StringConstraints(pattern=r"^[A-Za-z0-9-]{1,39}/[A-Za-z0-9_.-]{1,100}$")
    ]


def _start(s: Services, a: Access, w: Workspace, response: Response, **what: str) -> str:
    """The signed state. The cookie ties it to this browser: a link sent to somebody else would
    otherwise connect THEIR repository to the sender's workspace."""
    if not s.settings.github_configured:
        raise HTTPException(409, "this server has no GitHub App: public repositories only")
    browser = secrets.token_urlsafe(32)
    response.set_cookie(
        COOKIE,
        browser,
        max_age=900,
        path="/api/github/callback",
        httponly=True,
        secure=s.settings.web_origin.startswith("https://"),
        samesite="lax",
    )
    data = {"org": str(a.org_id), "workspace": str(w.id), "who": a.me.email, "browser": browser}
    return sign_state(s.settings.state_secret.get_secret_value(), {**data, **what})


def _install_url(s: Services, state: str) -> str:
    path = f"https://github.com/apps/{s.settings.github_app_slug}/installations/new"
    return f"{path}?{urlencode({'state': state})}"


@router.get("/orgs/{org_id}/workspaces/{workspace_id}/github")
async def install_link(
    workspace_id: uuid.UUID, a: Admin, s: S, response: Response
) -> dict[str, str]:
    w = await workspace_of(a, workspace_id)
    config = WorkspaceConfig.model_validate(w.config)
    if config.repository is None:
        raise HTTPException(409, "choose a repository first")
    state = _start(s, a, w, response, repo=config.repository.full_name)
    audit(a, "github.install_started", workspace=str(w.id))
    try:
        installed = await asyncio.to_thread(
            GitHub(s.settings).installed_on, config.repository.full_name
        )
    except GitHubError:
        installed = False  # the install page still works for a new installation
    if installed:
        # Already installed: GitHub's install page would open the installation's settings and
        # drop the state, so nobody comes back (2026-12-17). Signing in comes back with it, and
        # the callback finds the installation through the person's own access.
        query = urlencode({"client_id": s.settings.github_client_id, "state": state})
        return {"url": f"https://github.com/login/oauth/authorize?{query}"}
    return {"url": _install_url(s, state)}


@router.post("/orgs/{org_id}/workspaces/{workspace_id}/github/repository")
async def create_link(
    workspace_id: uuid.UUID, body: NewRepository, a: Admin, s: S, response: Response
) -> dict[str, str]:
    """Where the person agrees, on GitHub. The callback then creates the repository as them."""
    w = await workspace_of(a, workspace_id, lock=True)
    state = _start(s, a, w, response, create=body.full_name)
    w.checks = {k: v for k, v in w.checks.items() if k != "repository"}
    audit(a, "github.create_started", workspace=str(w.id))
    query = urlencode({"client_id": s.settings.github_client_id, "state": state})
    return {"url": f"https://github.com/login/oauth/authorize?{query}"}


@router.get("/github/callback")
async def callback(
    s: S, state: str, code: str = "", aqa_github: Annotated[str, Cookie()] = ""
) -> RedirectResponse:
    """GitHub sends the browser here. Who may do this is in the signed state; which
    installation it is comes from GitHub itself, never from the URL's installation_id."""
    secret = s.settings.state_secret.get_secret_value()
    try:
        data = read_state(secret, state)
        if not hmac.compare_digest(data.get("browser", "").encode(), aqa_github.encode()):
            raise GitHubError("this link was started in another browser: start from Settings")
        if "create" in data:
            return await _create(s, data, code)
        if not code:
            raise GitHubError("GitHub did not confirm: start again from Settings")
        github = GitHub(s.settings)
        installation = await asyncio.to_thread(github.installation_of_user, code, data["repo"])
    except GitHubError as exc:
        raise HTTPException(400, str(exc)) from exc
    async with s.db.tenant(uuid.UUID(data["org"])) as session:
        w = await session.scalar(
            select(Workspace).where(Workspace.id == uuid.UUID(data["workspace"])).with_for_update()
        )
        if w is None:
            raise HTTPException(404, "not found")
        config = WorkspaceConfig.model_validate(w.config)
        if config.repository is None or config.repository.full_name != data["repo"]:
            raise HTTPException(409, "the repository changed: start again from Settings")
        _connect(w, config, config.repository.model_copy(update={"installation_id": installation}))
        session.add(Audit(org_id=w.org_id, actor=data["who"], action="github.installed"))
    return _settings(s, data)


def _settings(s: Services, data: dict[str, str]) -> RedirectResponse:
    return RedirectResponse(f"{s.settings.web_origin}/orgs/{data['org']}/settings")


def _connect(w: Workspace, config: WorkspaceConfig, repository: Repository) -> None:
    new = config.model_copy(update={"repository": repository})
    w.config, w.version = new.model_dump(mode="json"), w.version + 1
    w.checks = {k: v for k, v in w.checks.items() if k != "repository"}


async def _create(s: Services, data: dict[str, str], code: str) -> RedirectResponse:
    made, problem = None, ""
    try:
        if not code:
            raise GitHubError("No repository was created: GitHub did not get your agreement.")
        made = await asyncio.to_thread(GitHub(s.settings).create_from_sample, code, data["create"])
    except NotInstalled as exc:
        if "installed" not in data:  # GitHub asks for the account, then comes back here
            again = {k: v for k, v in data.items() if k not in ("exp", "n")}
            secret = s.settings.state_secret.get_secret_value()
            return RedirectResponse(
                _install_url(s, sign_state(secret, {**again, "installed": "1"}))
            )
        problem = f"No repository was created: {exc}"
    except GitHubError as exc:
        problem = str(exc)
    message = None
    async with s.db.tenant(uuid.UUID(data["org"])) as session:
        w = await session.scalar(
            select(Workspace).where(Workspace.id == uuid.UUID(data["workspace"])).with_for_update()
        )
        if w is None:
            raise HTTPException(404, "not found")
        if made is None:  # shown in Settings, where the person comes back
            check = {"status": "failed", "message": problem, "at": now().isoformat()}
            w.checks = {**w.checks, "repository": check}
        else:
            _connect(w, WorkspaceConfig.model_validate(w.config), made)
            session.add(
                Audit(org_id=w.org_id, actor=data["who"], action="github.repository_created")
            )
            if made.installation_id is not None:  # test it at once: nothing left to press
                testing = {"status": "testing", "message": "", "at": None}
                w.checks = {**w.checks, "repository": testing}
                message = {
                    "kind": "check",
                    "org": data["org"],
                    "workspace": str(w.id),
                    "connection": "repository",
                    "version": w.version,
                }
    if message:
        await s.aws.send(s.settings.ingest_queue, message)
    return _settings(s, data)
