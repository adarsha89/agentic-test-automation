"""Super admins see every account and enable or disable it; nobody else can."""

import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from agentic_qa_server import accounts
from agentic_qa_server.db.session import Database
from tests.server.conftest import Client, url
from tests.server.test_accounts import new, operator  # noqa: F401 (fixtures)


@pytest.fixture
async def boss(http: Any, operator: None) -> Client:  # noqa: F811
    someone = Client(http, f"new-boss-{uuid.uuid4().hex[:8]}@example.test")
    assert (await someone.call("GET", "/me")).status_code == 403  # now the account is known
    assert accounts.main(["super-admin", someone.email]) == 0  # enables it too
    return someone


async def find(boss: Client, email: str) -> dict[str, Any]:
    found: list[dict[str, Any]] = await boss.ok("GET", "/accounts")
    return next(a for a in found if a["email"] == email)


async def test_a_super_admin_enables_and_disables(boss: Client, new: Client) -> None:  # noqa: F811
    assert (await boss.ok("GET", "/me"))["super_admin"] is True
    await new.call("GET", "/me")
    account = await find(boss, new.email)
    assert account["enabled"] is False

    await boss.ok("PUT", f"/accounts/{account['id']}", json={"enabled": True})
    assert (await new.ok("GET", "/me"))["super_admin"] is False
    await boss.ok("PUT", f"/accounts/{account['id']}", json={"enabled": False})
    assert (await new.call("GET", "/me")).status_code == 403

    owner = Database(url("aqa_owner", "owner"))
    async with owner.anyone() as session:
        query = (
            "SELECT actor_email, enabled FROM app.account_changes WHERE account = :id ORDER BY id"
        )
        rows = (await session.execute(text(query), {"id": account["id"]})).all()
    await owner.close()
    assert [tuple(r) for r in rows] == [(boss.email, True), (boss.email, False)]


async def test_no_super_admin_is_locked_out(boss: Client) -> None:
    me = await find(boss, boss.email)
    answer = await boss.call("PUT", f"/accounts/{me['id']}", json={"enabled": False})
    assert answer.status_code == 409
    await boss.ok("GET", "/me")


async def test_an_unknown_account_is_a_404(boss: Client) -> None:
    answer = await boss.call("PUT", f"/accounts/{uuid.uuid4()}", json={"enabled": True})
    assert answer.status_code == 404


async def test_an_organisation_admin_is_not_a_super_admin(ann: Client, boss: Client) -> None:
    target = (await find(boss, ann.email))["id"]
    assert (await ann.call("GET", "/accounts")).status_code == 404
    answer = await ann.call("PUT", f"/accounts/{target}", json={"enabled": True})
    assert answer.status_code == 404


async def test_the_right_can_be_taken_away(boss: Client) -> None:
    assert accounts.main(["not-super-admin", boss.email]) == 0
    assert (await boss.call("GET", "/accounts")).status_code == 404
    await boss.ok("GET", "/me")  # the account itself still works


async def refused(role: str, password: str, statement: str, **values: Any) -> str:
    db = Database(url(role, password))
    with pytest.raises(ProgrammingError) as error:
        async with db.anyone() as session:
            await session.execute(text(statement), values)
    await db.close()
    return str(error.value)


async def test_the_database_refuses_too(ann: Client, boss: Client) -> None:
    """Also if the API has a bug."""
    call = "SELECT app.set_account_enabled(:a, :a, true)"
    target = (await find(boss, ann.email))["id"]
    assert "only a super admin" in await refused("aqa_api", "api", call, a=target)
    assert "permission denied" in await refused("aqa_worker", "worker", call, a=target)
    for statement in (
        "UPDATE app.users SET super_admin = true",
        "INSERT INTO app.users (id, subject, email, name, super_admin, created_at) "
        "VALUES (gen_random_uuid(), 'x', 'x@example.test', '', true, now())",
        "DELETE FROM app.account_changes",
    ):
        assert "permission denied" in await refused("aqa_api", "api", statement)
