"""Tables. Every tenant table has org_id and a row-level security policy (versions/0001)."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import BigInteger, DateTime, ForeignKey, LargeBinary, MetaData, Text, false
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    metadata = MetaData(schema="app")
    type_annotation_map = {  # noqa: RUF012 (SQLAlchemy's own pattern)
        dict[str, Any]: JSONB,
        list[Any]: JSONB,
        datetime: DateTime(timezone=True),
        str: Text,
        bytes: LargeBinary,
        int: BigInteger,
    }


def _id() -> Mapped[uuid.UUID]:
    return mapped_column(primary_key=True, default=uuid.uuid4)


def _org() -> Mapped[uuid.UUID]:
    return mapped_column(ForeignKey("app.orgs.id", ondelete="CASCADE"), index=True)


def _workspace() -> Mapped[uuid.UUID]:
    return mapped_column(ForeignKey("app.workspaces.id", ondelete="CASCADE"), index=True)


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = _id()
    subject: Mapped[str] = mapped_column(unique=True)  # the login provider's id
    email: Mapped[str]
    name: Mapped[str] = mapped_column(default="")
    # Off for everyone new. Only the owner role may change it (versions/0002, accounts.py), so
    # there is no Python default: the API may not even name this column in an INSERT.
    enabled: Mapped[bool] = mapped_column(server_default=false())
    # May see every account and enable or disable it (api/accounts.py). Given only by accounts.py.
    super_admin: Mapped[bool] = mapped_column(server_default=false())
    created_at: Mapped[datetime] = mapped_column(default=now)


class Org(Base):
    __tablename__ = "orgs"
    id: Mapped[uuid.UUID] = _id()
    name: Mapped[str]
    monthly_token_budget: Mapped[int] = mapped_column(default=5_000_000)
    max_active_runs: Mapped[int] = mapped_column(default=2)
    retention_days: Mapped[int] = mapped_column(default=90)
    tracing: Mapped[bool] = mapped_column(default=False)
    logo: Mapped[str | None]  # schemas.Logo: a checked data: URL of a small image
    created_at: Mapped[datetime] = mapped_column(default=now)


class Member(Base):
    __tablename__ = "members"
    id: Mapped[uuid.UUID] = _id()
    org_id: Mapped[uuid.UUID] = _org()
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("app.users.id"))  # None: invited
    email: Mapped[str]
    role: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now)


class Workspace(Base):
    __tablename__ = "workspaces"
    id: Mapped[uuid.UUID] = _id()
    org_id: Mapped[uuid.UUID] = _org()
    name: Mapped[str]
    config: Mapped[dict[str, Any]] = mapped_column(default=dict)  # schemas.WorkspaceConfig
    version: Mapped[int] = mapped_column(default=1)
    checks: Mapped[dict[str, Any]] = mapped_column(default=dict)  # connection -> last test
    proof_token: Mapped[str]  # what the customer publishes on the target domain
    created_at: Mapped[datetime] = mapped_column(default=now)


class Secret(Base):
    __tablename__ = "secrets"
    id: Mapped[uuid.UUID] = _id()
    org_id: Mapped[uuid.UUID] = _org()
    workspace_id: Mapped[uuid.UUID] = _workspace()
    name: Mapped[str]
    ciphertext: Mapped[bytes]  # KMS, bound to org + workspace + name (aws.Vault)
    set_at: Mapped[datetime] = mapped_column(default=now)
    set_by: Mapped[str]


class Upload(Base):
    __tablename__ = "uploads"
    id: Mapped[uuid.UUID] = _id()
    org_id: Mapped[uuid.UUID] = _org()
    workspace_id: Mapped[uuid.UUID] = _workspace()
    purpose: Mapped[str]  # story | knowledge
    name: Mapped[str]  # the customer's file name: a label only, never a path
    key: Mapped[str]  # generated object key
    size: Mapped[int] = mapped_column(default=0)
    status: Mapped[str] = mapped_column(default="new")  # new waiting indexing ready failed
    error: Mapped[str] = mapped_column(default="")
    chunks: Mapped[int] = mapped_column(default=0)
    created_by: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now)


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[uuid.UUID] = _id()
    org_id: Mapped[uuid.UUID] = _org()
    workspace_id: Mapped[uuid.UUID] = _workspace()
    mode: Mapped[str]  # create | rerun | repo_tests
    title: Mapped[str]
    request: Mapped[dict[str, Any]]  # schemas.NewRun
    # H4: the settings, prompt versions and repo commit this run started with. No secrets.
    frozen: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(default="queued")
    step: Mapped[str] = mapped_column(default="")  # what is running now
    question: Mapped[dict[str, Any] | None]  # the open gate, exactly as shown to people
    question_id: Mapped[str | None]
    question_hash: Mapped[str | None]
    answer: Mapped[dict[str, Any] | None]  # given, not yet applied by a worker
    outcome: Mapped[dict[str, Any] | None]  # results for the run page, when there are any
    error: Mapped[str] = mapped_column(default="")
    cancel_requested: Mapped[bool] = mapped_column(default=False)
    attempts: Mapped[int] = mapped_column(default=0)
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    cache_read_tokens: Mapped[int] = mapped_column(default=0)  # both are part of input_tokens
    cache_write_tokens: Mapped[int] = mapped_column(default=0)
    lease_owner: Mapped[str | None]
    lease_until: Mapped[datetime | None]
    created_by: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=now, index=True)
    finished_at: Mapped[datetime | None]


class RunEvent(Base):
    __tablename__ = "run_events"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    org_id: Mapped[uuid.UUID] = _org()
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("app.runs.id", ondelete="CASCADE"), index=True
    )
    at: Mapped[datetime] = mapped_column(default=now)
    step: Mapped[str]
    detail: Mapped[str] = mapped_column(default="")


class Audit(Base):
    """Append-only: no role but the owner may update or delete a row."""

    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    org_id: Mapped[uuid.UUID] = _org()
    run_id: Mapped[uuid.UUID | None]
    actor: Mapped[str]
    action: Mapped[str]
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict)
    content_hash: Mapped[str | None]
    at: Mapped[datetime] = mapped_column(default=now)
