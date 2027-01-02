"""A real PostgreSQL (row-level security can't be faked), AWS by moto, login replaced.

    SERVER_TEST_PG=127.0.0.1:55432 uv run pytest tests/server      # see the README
Without SERVER_TEST_PG the tests that need the database are skipped."""

import os
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

import boto3
import httpx
import pytest
from fastapi import Request
from moto import mock_aws
from sqlalchemy import text

from agentic_qa_server.api.app import create_app
from agentic_qa_server.api.auth import Services, claims
from agentic_qa_server.aws import Aws
from agentic_qa_server.db.session import Database
from agentic_qa_server.settings import ServerSettings

PG = os.environ.get("SERVER_TEST_PG", "")


@pytest.fixture
def pg(socket_enabled: None) -> str:
    if not PG:
        pytest.skip("SERVER_TEST_PG is not set")
    return PG


def url(role: str, password: str) -> str:
    return f"postgresql+psycopg://{role}:{password}@{PG}/agentic_qa"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> ServerSettings:
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(key, "test")
    return ServerSettings.model_validate(
        {
            "database_url": url("aqa_api", "api"),
            "state_secret": "state-secret",
            "launcher_token": "launcher-token",
            "require_domain_proof": False,
        }
    )


@pytest.fixture
def aws(settings: ServerSettings) -> Iterator[Aws]:
    with mock_aws():
        region = settings.aws_region
        boto3.client("s3", region_name=region).create_bucket(Bucket=settings.bucket)
        for queue in (settings.runs_queue, settings.ingest_queue):
            boto3.client("sqs", region_name=region).create_queue(QueueName=queue)
        kms = boto3.client("kms", region_name=region)
        key = kms.create_key()["KeyMetadata"]["KeyId"]
        kms.create_alias(AliasName=settings.kms_key, TargetKeyId=key)
        yield Aws(settings)


@dataclass
class Client:
    """One signed-in person."""

    http: httpx.AsyncClient
    email: str
    org: str = ""
    workspace: str = ""
    seen: list[int] = field(default_factory=list)

    async def call(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        return await self.http.request(
            method, f"/api{path}", headers={"x-test-user": self.email}, **kwargs
        )

    async def ok(self, method: str, path: str, **kwargs: Any) -> Any:
        answer = await self.call(method, path, **kwargs)
        assert answer.status_code < 300, (method, path, answer.status_code, answer.text)
        return answer.json() if answer.content else None

    @property
    def at(self) -> str:
        return f"/orgs/{self.org}/workspaces/{self.workspace}"


@pytest.fixture
async def http(pg: str, settings: ServerSettings, aws: Aws) -> AsyncIterator[httpx.AsyncClient]:
    db = Database(settings.database_url.get_secret_value())
    app = create_app(Services(settings=settings, db=db, aws=aws, jwks=None))  # type: ignore[arg-type]

    owner = Database(url("aqa_owner", "owner"))

    async def who(request: Request) -> dict[str, Any]:
        email = request.headers["x-test-user"]
        if not email.startswith("new-"):  # everyone else was enabled by an operator
            async with owner.anyone() as session:
                await session.execute(
                    text(
                        "INSERT INTO app.users (id, subject, email, name, enabled, created_at) "
                        "VALUES (gen_random_uuid(), :email, :email, '', true, now()) "
                        "ON CONFLICT DO NOTHING"
                    ),
                    {"email": email},
                )
        return {"sub": email, "email": email, "email_verified": True, "name": email.split("@")[0]}

    app.dependency_overrides[claims] = who
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    await db.close()
    await owner.close()


async def person_with_org(http: httpx.AsyncClient, name: str) -> Client:
    someone = Client(http, f"{name}-{uuid.uuid4().hex[:8]}@example.test")
    made = await someone.ok("POST", "/orgs", json={"name": f"{name} Inc"})
    someone.org, someone.workspace = made["id"], made["workspace_id"]
    return someone


@pytest.fixture
async def ann(http: httpx.AsyncClient) -> Client:
    return await person_with_org(http, "ann")


@pytest.fixture
async def bob(http: httpx.AsyncClient) -> Client:
    return await person_with_org(http, "bob")


async def member(admin: Client, role: str) -> Client:
    someone = Client(admin.http, f"{role}-{uuid.uuid4().hex[:8]}@example.test", admin.org)
    someone.workspace = admin.workspace
    body = {"email": someone.email, "role": role}
    await admin.ok("POST", f"/orgs/{admin.org}/members", json=body)
    await someone.ok("GET", "/me")  # accepts the invite
    return someone


DRY = {"mode": "create", "story": "As a user I can log in", "dry_run": True}
