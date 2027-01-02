"""DB facts (Step 11c, D63/D64): which seed users do the failed tests log in as?

Asked through our own read-only MCP server (tools/mcp_servers.db_server). The answer is a
FACT for Step 8, applied in code by analysis.guard.data_guard; it is not shown to the model.
"""

import re
from collections.abc import Iterable, Mapping, Sequence

from agentic_qa.state import GeneratedScript, SeedFact
from agentic_qa.tools.mcp_client import ToolCaller, loads

# loginPage.login('admin', ...) -> admin (the POM's login action)
_LOGIN_USER = re.compile(r"""\.login\(\s*(['"])([\w.@-]{1,64})\1""")
# credentials.admin.username -> the user name of the test user "admin"
_CREDENTIALS = re.compile(r"\bcredentials\.(\w+)\.username\b")


def usernames_in(
    scripts: Iterable[GeneratedScript], test_ids: Iterable[str], users: Mapping[str, str]
) -> list[str]:
    wanted = set(test_ids)
    found = [users_of(s.code, users) for s in scripts if wanted & set(s.scenario_ids)]
    return sorted(set().union(*found))


def users_of(script_code: str, users: Mapping[str, str]) -> set[str]:
    """users: credentials.<name> -> the user name. A name nobody has is reported as it is."""
    typed = {m.group(2) for m in _LOGIN_USER.finditer(script_code)}
    return typed | {users.get(m[1], m[1]) for m in _CREDENTIALS.finditer(script_code)}


async def seed_facts(db: ToolCaller, usernames: Sequence[str]) -> tuple[SeedFact, ...]:
    facts: list[SeedFact] = []
    for name in usernames:
        answer = loads(await db.call("user_exists", {"username": name}))
        if isinstance(answer, dict) and isinstance(answer.get("exists"), bool):
            facts.append(
                SeedFact(username=name, exists=answer["exists"], locked=answer.get("locked"))
            )
    return tuple(facts)
