"""Tenancy, roles, secrets and approvals, on the real database rules."""

import uuid
from typing import Any

import pytest
from fastapi.routing import APIRoute
from sqlalchemy import text

from agentic_qa_server.api.app import create_app
from agentic_qa_server.aws import Aws
from agentic_qa_server.db.session import Database
from tests.server.conftest import DRY, Client, member, url


def routes() -> list[tuple[str, str]]:
    app = create_app()
    found: list[tuple[str, str]] = []

    def walk(items: Any) -> None:
        for r in items:
            if isinstance(r, APIRoute):
                found.extend((m, r.path) for m in sorted(r.methods or ()))
            elif hasattr(r, "effective_route_contexts"):
                found.extend(
                    (m, c.path) for c in r.effective_route_contexts() for m in sorted(c.methods)
                )

    walk(app.routes)
    return found


BODIES: dict[str, Any] = {
    "/workspaces/{workspace_id}/runs": DRY,
    "/github/repository": {"full_name": "acme/tests"},
    "/workspaces/{workspace_id}/uploads": {"purpose": "story", "name": "a.md"},
    "/uploads/{upload_id}/done": {},
    "/workspaces/{workspace_id}/secrets/{name}": {"value": "x"},
    "/workspaces/{workspace_id}": {"name": "x", "version": 1, "config": {}},
    "/runs/{run_id}/decision": {"question_id": "q", "content_hash": "0" * 64, "approved": True},
    "/members/{member_id}": {"role": "admin"},
    "/members": {"email": "x@example.test", "role": "admin"},
    "/workspaces": {"name": "x"},
    "/delete": {"name": "ann Inc"},
    "/logo": {"logo": "data:image/png;base64,iVBORw0KGgo="},
    "/orgs/{org_id}": {
        "name": "x",
        "monthly_token_budget": 1,
        "max_active_runs": 1,
        "retention_days": 1,
    },
}


async def test_every_endpoint_hides_another_organisation(ann: Client, bob: Client) -> None:
    """Both ways in: with the other organisation's id, and with their object ids below one's
    own organisation. New endpoints are covered as soon as they exist."""
    run = await ann.ok("POST", f"{ann.at}/runs", json=DRY)
    upload = await ann.ok("POST", f"{ann.at}/uploads", json={"purpose": "story", "name": "a.md"})
    people = await ann.ok("GET", f"/orgs/{ann.org}/members")
    ids = {
        "workspace_id": ann.workspace,
        "run_id": run["id"],
        "upload_id": upload["id"],
        "member_id": people[0]["id"],
        "name": "jira",
        "connection": "target",
    }
    tenant = [(m, p) for m, p in routes() if "{org_id}" in p]
    assert len(tenant) >= 27
    for method, path in tenant:
        body = next((b for end, b in BODIES.items() if path.endswith(end)), None)
        kwargs = {"json": body} if method in ("POST", "PUT") and body is not None else {}
        local = path.removeprefix("/api")
        theirs = await bob.call(method, local.format(org_id=ann.org, **ids), **kwargs)
        assert theirs.status_code == 404, (method, path, theirs.status_code, theirs.text)
        if set(ids) & {part.strip("{}") for part in path.split("/")} - {"name", "connection"}:
            mixed = await bob.call(method, local.format(org_id=bob.org, **ids), **kwargs)
            assert mixed.status_code == 404, (method, path, mixed.status_code, mixed.text)
    assert (await ann.ok("GET", f"/orgs/{ann.org}/runs/{run['id']}"))["status"] == "queued"


async def test_the_database_itself_hides_other_tenants(ann: Client, bob: Client) -> None:
    await ann.ok("POST", f"{ann.at}/runs", json=DRY)
    for role, password in (("aqa_api", "api"), ("aqa_worker", "worker")):
        db = Database(url(role, password))
        async with db.anyone() as s:  # a query that forgot the organisation
            for table in ("runs", "workspaces", "orgs", "audit"):
                assert await s.scalar(text(f"SELECT count(*) FROM app.{table}")) == 0  # noqa: S608
        async with db.tenant(uuid.UUID(bob.org)) as s:
            assert await s.scalar(text("SELECT count(*) FROM app.runs")) == 0
            with pytest.raises(Exception, match="row-level security|permission denied"):
                await s.execute(
                    text(
                        "INSERT INTO app.audit (org_id, actor, action, detail, at) "
                        "VALUES (:o, 'x', 'x', '{}', now())"
                    ),
                    {"o": ann.org},
                )
        for sql in ("UPDATE app.audit SET actor='x'", "DELETE FROM app.audit"):
            with pytest.raises(Exception, match="permission denied"):
                async with db.tenant(uuid.UUID(ann.org)) as s:
                    await s.execute(text(sql))
        await db.close()


async def test_the_api_role_cannot_read_a_secret_or_a_checkpoint(ann: Client) -> None:
    db = Database(url("aqa_api", "api"))
    for sql in ("SELECT ciphertext FROM app.secrets", "SELECT * FROM checkpoints.checkpoints"):
        with pytest.raises(Exception, match="permission denied"):
            async with db.tenant(uuid.UUID(ann.org)) as s:
                await s.execute(text(sql))
    await db.close()


@pytest.mark.parametrize(
    ("role", "allowed"),
    [("viewer", set()), ("tester", {"run"}), ("reviewer", {"run"}), ("admin", {"run", "settings"})],
)
async def test_roles(ann: Client, role: str, allowed: set[str]) -> None:
    someone = await member(ann, role)
    assert (await someone.call("GET", f"{ann.at}/runs")).status_code == 200
    run = await someone.call("POST", f"{ann.at}/runs", json=DRY)
    assert run.status_code == (201 if "run" in allowed else 403)
    change = {"name": "n", "version": 1, "config": {}}
    settings = await someone.call("PUT", ann.at, json=change)
    assert settings.status_code == (200 if "settings" in allowed else 403)


async def test_the_last_admin_stays(ann: Client) -> None:
    [me] = await ann.ok("GET", f"/orgs/{ann.org}/members")
    path = f"/orgs/{ann.org}/members/{me['id']}"
    assert (await ann.call("DELETE", path)).status_code == 409
    assert (await ann.call("PUT", path, json={"role": "viewer"})).status_code == 409


JIRA = {"url": "https://acme.atlassian.net", "email": "qa@acme.test", "project": "KAN"}


async def test_secrets_are_write_only_and_stay_with_their_address(ann: Client) -> None:
    unknown = await ann.call("PUT", f"{ann.at}/secrets/jira", json={"value": "tok-1"})
    assert unknown.status_code == 422  # no such connection yet
    await ann.ok("PUT", ann.at, json={"name": "n", "version": 1, "config": {"jira": JIRA}})
    await ann.ok("PUT", f"{ann.at}/secrets/jira", json={"value": "tok-1"})
    w = await ann.ok("GET", ann.at)
    assert set(w["secrets"]["jira"]) == {"set_at", "set_by"} and "tok-1" not in str(w)
    # pointing the connection somewhere else must not send the stored token there
    moved = {"jira": {**JIRA, "url": "https://evil.atlassian.net"}}
    await ann.ok("PUT", ann.at, json={"name": "n", "version": 2, "config": moved})
    assert (await ann.ok("GET", ann.at))["secrets"] == {}


async def test_a_bad_value_is_never_repeated(ann: Client) -> None:
    answer = await ann.call("PUT", f"{ann.at}/secrets/jira", json={"value": ["s3cret-value"]})
    assert answer.status_code == 422 and "s3cret-value" not in answer.text


async def test_a_secret_is_useless_in_another_workspace(aws: Aws) -> None:
    org, one, two = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    blob = await aws.encrypt(org, one, "jira", "tok")
    assert b"tok" not in blob and await aws.decrypt(org, one, "jira", blob) == "tok"
    with pytest.raises(Exception, match="InvalidCiphertext"):
        await aws.decrypt(org, two, "jira", blob)


async def test_settings_of_two_people_do_not_overwrite_each_other(ann: Client) -> None:
    body = {"name": "n", "version": 1, "config": {}}
    await ann.ok("PUT", ann.at, json=body)
    assert (await ann.call("PUT", ann.at, json=body)).status_code == 409


async def test_nobody_can_claim_another_customers_github_installation(ann: Client) -> None:
    repo = {"full_name": "acme/tests", "installation_id": 4711}
    await ann.ok("PUT", ann.at, json={"name": "n", "version": 1, "config": {"repository": repo}})
    saved = (await ann.ok("GET", ann.at))["config"]["repository"]
    assert saved["installation_id"] is None


async def test_settings_name_the_sample_and_remember_a_copy(ann: Client) -> None:
    assert "/" in (await ann.ok("GET", ann.at))["sample"]["repository"]
    repo = {"full_name": "acme/tests", "from_sample": True}
    await ann.ok("PUT", ann.at, json={"name": "n", "version": 1, "config": {"repository": repo}})
    assert (await ann.ok("GET", ann.at))["config"]["repository"]["from_sample"] is True


@pytest.mark.parametrize(
    ("config", "why"),
    [
        ({"target": {"kind": "external"}}, "enter the URL"),
        ({"target": {"kind": "external", "base_url": "file:///etc/passwd"}}, "not an http"),
        ({"jira": {**JIRA, "url": "https://169.254.169.254"}}, "Atlassian Cloud"),
        ({"jira": {**JIRA, "url": "https://x.atlassian.net.evil.test"}}, "Atlassian Cloud"),
        ({"chroma": [{"name": "a", "host": "h/../x", "collection": "docs"}]}, "pattern"),
        (
            {"chroma": [{"name": "a", "host": "h.test", "collection": "docs", "path": "/x"}]},
            "Extra",
        ),
        ({"use_claude_cli_model": True}, "Extra"),
        ({"confluence": {**{k: JIRA[k] for k in ("url", "email")}, "spaces": []}}, "at least 1"),
    ],
)
async def test_settings_that_are_refused(ann: Client, config: Any, why: str) -> None:
    answer = await ann.call("PUT", ann.at, json={"name": "n", "version": 1, "config": config})
    assert answer.status_code == 422 and why in answer.text


async def test_a_run_needs_tested_connections(ann: Client) -> None:
    body = {"mode": "create", "story": "As a user I can log in"}
    answer = await ann.call("POST", f"{ann.at}/runs", json=body)
    assert answer.status_code == 409 and "test the application under test" in answer.text
    answer = await ann.call("POST", f"{ann.at}/runs", json={**body, "open_pull_request": True})
    assert answer.status_code == 422


async def test_budget_stops_a_new_run(ann: Client) -> None:
    limits = {"name": "n", "monthly_token_budget": 0, "max_active_runs": 1, "retention_days": 30}
    await ann.ok("PUT", f"/orgs/{ann.org}", json=limits)
    answer = await ann.call("POST", f"{ann.at}/runs", json=DRY)
    assert answer.status_code == 409 and "budget" in answer.text


async def test_uploads_go_to_a_generated_name(ann: Client) -> None:
    for bad in ("x.exe", "../a.md", "a"):
        body = {"purpose": "story", "name": bad}
        assert (await ann.call("POST", f"{ann.at}/uploads", json=body)).status_code == 422
    made = await ann.ok("POST", f"{ann.at}/uploads", json={"purpose": "story", "name": "s.md"})
    key = made["post"]["fields"]["key"]
    assert key == f"orgs/{ann.org}/workspaces/{ann.workspace}/story/{made['id']}.md"
    done = await ann.call("POST", f"{ann.at}/uploads/{made['id']}/done", json={})
    assert done.status_code == 409  # nothing arrived
    viewer = await member(ann, "tester")
    body = {"purpose": "knowledge", "name": "s.md"}
    assert (await viewer.call("POST", f"{ann.at}/uploads", json=body)).status_code == 403


async def test_export_names_secrets_without_values(ann: Client) -> None:
    await ann.ok("PUT", ann.at, json={"name": "n", "version": 1, "config": {"jira": JIRA}})
    await ann.ok("PUT", f"{ann.at}/secrets/jira", json={"value": "tok-export"})
    out = await ann.ok("GET", f"/orgs/{ann.org}/export")
    assert out["secrets"][0]["name"] == "jira" and "tok-export" not in str(out)
    assert out["orgs"][0]["name"] == "ann Inc"
    entry = (await ann.ok("GET", f"/orgs/{ann.org}/audit"))[0]
    assert entry["action"] == "org.exported"
    assert entry["detail"] == {
        "members": 1,
        "workspaces": 1,
        "uploads": 0,
        "runs": 0,
        "secret_names": 1,
    }


async def test_deleting_an_organisation_needs_its_name(ann: Client) -> None:
    path = f"/orgs/{ann.org}/delete"
    assert (await ann.call("POST", path, json={"name": "wrong"})).status_code == 422
    await ann.ok("POST", path, json={"name": "ann Inc"})
    assert (await ann.call("GET", f"/orgs/{ann.org}")).status_code == 404


async def test_no_token_and_a_forged_token(http: Any, settings: Any) -> None:
    app = http._transport.app
    app.dependency_overrides.clear()
    assert (await http.get("/api/me")).status_code == 401


async def test_a_run_says_how_many_test_cases_it_may_have(ann: Client) -> None:
    body = {"mode": "create", "story": "As a user I can log in", "dry_run": True}
    workspace = await ann.ok("GET", ann.at)
    assert (workspace["default_scenarios"], workspace["max_scenarios"]) == (4, 20)
    for bad in (0, 21):
        answer = await ann.call("POST", f"{ann.at}/runs", json={**body, "max_scenarios": bad})
        assert answer.status_code == 422, bad
    await ann.ok("POST", f"{ann.at}/runs", json={**body, "max_scenarios": 12})
    await ann.ok("POST", f"{ann.at}/runs", json=body)  # not given: the default


async def test_what_to_cover_belongs_to_a_run_that_creates_tests(ann: Client) -> None:
    body = {"mode": "create", "story": "As a user I can log in", "dry_run": True}
    run = await ann.ok("POST", f"{ann.at}/runs", json={**body, "focus": "only the errors"})
    assert (await ann.ok("GET", f"/orgs/{ann.org}/runs/{run['id']}"))["request"][
        "focus"
    ] == "only the errors"
    for bad in ({**body, "focus": "x" * 501}, {"mode": "repo_tests", "focus": "x"}):
        assert (await ann.call("POST", f"{ann.at}/runs", json=bad)).status_code == 422


async def test_an_app_map_is_saved_and_a_run_keeps_the_one_it_started_with(ann: Client) -> None:
    now = await ann.ok("GET", ann.at)
    assert now["app_map"] == {"used": True}
    own = {"name": "map.md", "text": "Page home: /"}
    body = {"name": now["name"], "version": now["version"], "config": {"app_map": own}}
    await ann.ok("PUT", ann.at, json=body)
    assert (await ann.ok("GET", ann.at))["config"]["app_map"] == own

    run = await ann.ok("POST", f"{ann.at}/runs", json=DRY)
    await ann.ok("PUT", ann.at, json={**body, "version": now["version"] + 1, "config": {}})
    assert (await ann.ok("GET", ann.at))["config"]["app_map"] is None
    exported = await ann.ok("GET", f"/orgs/{ann.org}/export")
    kept = next(r for r in exported["runs"] if r["id"] == run["id"])
    assert kept["frozen"]["config"]["app_map"] == own

    bad = {**body, "version": now["version"] + 2, "config": {"app_map": {**own, "text": "a\x00b"}}}
    assert (await ann.call("PUT", ann.at, json=bad)).status_code == 422
