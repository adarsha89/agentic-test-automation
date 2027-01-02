"""New accounts are disabled; only the operator's command enables them."""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from agentic_qa_server import accounts
from agentic_qa_server.db.session import Database
from agentic_qa_server.settings import get_settings
from tests.server.conftest import Client, url


@pytest.fixture
def operator(pg: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SERVER_DATABASE_URL", url("aqa_owner", "owner"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def new(http: Any) -> Client:
    return Client(http, f"new-{uuid.uuid4().hex[:8]}@example.test")


async def test_a_new_account_is_disabled_until_it_is_enabled(
    ann: Client, new: Client, operator: None, capsys: pytest.CaptureFixture[str]
) -> None:
    invite = {"email": new.email, "role": "viewer"}  # an invitation does not enable anyone
    await ann.ok("POST", f"/orgs/{ann.org}/members", json=invite)
    for method, path, body in (
        ("GET", "/me", None),
        ("POST", "/orgs", {"name": "New Inc"}),
        ("GET", f"/orgs/{ann.org}", None),
    ):
        refused = await new.call(method, path, json=body)
        assert refused.status_code == 403 and "not enabled" in refused.json()["detail"]

    assert accounts.main(["list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert any(line.startswith("disabled") and new.email in line for line in listed)

    assert accounts.main(["enable", new.email.upper()]) == 0
    assert [o["id"] for o in (await new.ok("GET", "/me"))["orgs"]] == [ann.org]
    await new.ok("GET", f"/orgs/{ann.org}")

    assert accounts.main(["disable", new.email]) == 0  # works at once, and for this one only
    assert (await new.call("GET", f"/orgs/{ann.org}")).status_code == 403
    await ann.ok("GET", "/me")


async def test_an_unknown_address_changes_nothing(
    new: Client, operator: None, capsys: pytest.CaptureFixture[str]
) -> None:
    await new.call("GET", "/me")
    assert accounts.main(["enable", new.email, "typo@example.test"]) == 1
    assert "typo@example.test" in capsys.readouterr().err
    assert (await new.call("GET", "/me")).status_code == 403


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE app.users SET enabled = true",
        "INSERT INTO app.users (id, subject, email, name, enabled, created_at) "
        "VALUES (gen_random_uuid(), 'x', 'x@example.test', '', true, now())",
    ],
)
async def test_the_api_role_cannot_enable_anyone(pg: str, statement: str) -> None:
    db = Database(url("aqa_api", "api"))
    with pytest.raises(ProgrammingError, match="permission denied"):
        async with db.anyone() as session:
            await session.execute(text(statement))
    await db.close()
