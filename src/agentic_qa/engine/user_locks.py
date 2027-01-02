"""One test user per scenario being explored: an app may keep data per user (a cart), so two
browsers logged in as the same one would change what the other sees.

The locks are shared by every run of this process, not only by the workers of one run. Another
process has its own: two server workers on one external app are not kept apart by this.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from agentic_qa.engine.config import EngineConfig, TargetUser

POLL_S = 0.2  # a user is held for minutes

_in_use: set[tuple[str, str]] = set()  # (origin of the app, user name)


@asynccontextmanager
async def reserved_user(
    settings: EngineConfig, prefer: int = 0
) -> AsyncIterator[TargetUser | None]:
    """A user nobody else has until the block ends, however it ends; waits while all are taken.
    prefer: where to start looking, so that the scenarios of a plan get different users. None:
    the app has no test users, so there is nothing to share."""
    users = settings.parallel_users
    if not users:
        yield None
        return
    start = prefer % len(users)
    ordered = [*users[start:], *users[:start]]
    app = settings.target_origin
    # no await between finding a free one and taking it: no other task can get in between
    while True:
        user = next((u for u in ordered if (app, u.username) not in _in_use), None)
        if user is not None:
            break
        await asyncio.sleep(POLL_S)
    key = (app, user.username)
    _in_use.add(key)
    try:
        yield user
    finally:
        _in_use.discard(key)
