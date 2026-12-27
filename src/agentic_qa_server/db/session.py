"""Database access. Every tenant query runs inside `tenant(org_id)`: the organisation is set
for that one transaction, and PostgreSQL hides every other organisation's rows."""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


class Database:
    def __init__(self, url: str) -> None:
        self.engine = create_async_engine(url, pool_pre_ping=True, pool_size=10)
        self._new = async_sessionmaker(self.engine, expire_on_commit=False)

    @asynccontextmanager
    async def _begin(self, **values: str) -> AsyncIterator[AsyncSession]:
        async with self._new() as session, session.begin():
            for name, value in values.items():  # local to this transaction: never leaks
                await session.execute(select(func.set_config(f"app.{name}", value, True)))
            yield session

    @asynccontextmanager
    async def tenant(self, org_id: uuid.UUID) -> AsyncIterator[AsyncSession]:
        async with self._begin(org_id=str(org_id)) as session:
            yield session

    @asynccontextmanager
    async def person(self, user_id: uuid.UUID, email: str = "") -> AsyncIterator[AsyncSession]:
        """One signed-in person, no organisation yet: their memberships and invites only."""
        async with self._begin(user_id=str(user_id), user_email=email) as session:
            yield session

    @asynccontextmanager
    async def anyone(self) -> AsyncIterator[AsyncSession]:
        """No tenant at all: only the users table returns rows."""
        async with self._begin() as session:
            yield session

    async def close(self) -> None:
        await self.engine.dispose()
