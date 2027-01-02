"""Who is asking (OIDC access token), and what they may do (membership + role).

The organisation in the URL only SELECTS one of the caller's own memberships, looked up in the
database on every request: no membership means 404, as if it did not exist."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, Request
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from agentic_qa_server.aws import Aws
from agentic_qa_server.db.models import Member, User
from agentic_qa_server.db.session import Database
from agentic_qa_server.schemas import RANK
from agentic_qa_server.settings import ServerSettings


@dataclass
class Services:
    settings: ServerSettings
    db: Database
    aws: Aws
    jwks: jwt.PyJWKClient


def services(request: Request) -> Services:
    found: Services = request.app.state.services
    return found


S = Annotated[Services, Depends(services)]


async def claims(request: Request, s: S) -> dict[str, Any]:
    """The verified token. Tests replace this one function."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "sign in first")
    try:
        key = await asyncio.to_thread(s.jwks.get_signing_key_from_jwt, token)
        found: dict[str, Any] = jwt.decode(
            token,
            key.key,
            algorithms=["RS256", "ES256"],
            audience=s.settings.oidc_audience,
            issuer=s.settings.oidc_issuer,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(401, "your session has ended: sign in again") from exc
    # Cognito's ID token has the same audience (the client ID) and is not meant for an API
    if found.get("token_use", "access") != "access":
        raise HTTPException(401, "your session has ended: sign in again")
    return found


@dataclass(frozen=True)
class Person:
    id: uuid.UUID
    email: str
    name: str
    super_admin: bool = False


NOT_ENABLED = (
    "Your account is not enabled yet. Ask the operator of this app to enable it, then reload "
    "this page."
)


async def person(s: S, token: Annotated[dict[str, Any], Depends(claims)]) -> Person:
    email = str(token.get("email", "")).lower()
    if not email or token.get("email_verified") is not True:
        raise HTTPException(403, "confirm your email address first")
    name = str(token.get("name", ""))[:200]
    async with s.db.anyone() as session:
        values = {"id": uuid.uuid4(), "subject": str(token["sub"]), "email": email, "name": name}
        statement = insert(User).values(values)
        statement = statement.on_conflict_do_update(
            index_elements=[User.subject], set_={"email": email, "name": name}
        )
        found = (
            await session.execute(statement.returning(User.id, User.enabled, User.super_admin))
        ).one()
    # after the transaction: the account must be stored, so that an operator can enable it
    if not found.enabled:
        raise HTTPException(403, NOT_ENABLED)
    return Person(found.id, email, name, found.super_admin)


Me = Annotated[Person, Depends(person)]


async def super_admin(who: Me) -> Person:
    if not who.super_admin:
        raise HTTPException(404, "not found")
    return who


SuperAdmin = Annotated[Person, Depends(super_admin)]


async def accept_invites(s: Services, me: Person) -> None:
    async with s.db.person(me.id, me.email) as session:
        await session.execute(
            update(Member)
            .where(Member.user_id.is_(None))
            .values(user_id=me.id)
            .execution_options(synchronize_session=False)
        )


@dataclass(frozen=True)
class Access:
    """A person inside one organisation, with an open transaction limited to its rows."""

    org_id: uuid.UUID
    me: Person
    role: str
    db: AsyncSession

    def need(self, role: str) -> None:
        if RANK[self.role] < RANK[role]:
            raise HTTPException(403, f"this needs the {role} role; yours is {self.role}")


async def role_in(s: Services, me: Person, org_id: uuid.UUID) -> str:
    async with s.db.person(me.id) as session:
        found = await session.scalar(
            select(Member.role)
            .join(User, User.id == Member.user_id)
            # enabled: a live timeline asks only this again, not person()
            .where(Member.org_id == org_id, Member.user_id == me.id, User.enabled)
        )
    if found is None:
        raise HTTPException(404, "not found")
    return found


def access(minimum: str) -> Callable[..., AsyncIterator[Access]]:
    async def open_access(org_id: uuid.UUID, s: S, me: Me) -> AsyncIterator[Access]:
        role = await role_in(s, me, org_id)
        async with s.db.tenant(org_id) as session:
            found = Access(org_id, me, role, session)
            found.need(minimum)
            yield found

    return open_access


# scope="function": the transaction commits BEFORE the answer is sent, so a client that got
# "created" can read it, and a worker that gets the message finds the row.
Viewer = Annotated[Access, Depends(access("viewer"), scope="function")]
Tester = Annotated[Access, Depends(access("tester"), scope="function")]
Reviewer = Annotated[Access, Depends(access("reviewer"), scope="function")]
Admin = Annotated[Access, Depends(access("admin"), scope="function")]

After = Callable[[], Coroutine[Any, Any, None]]
