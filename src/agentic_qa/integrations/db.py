"""DB facts (Step 11c, D63/D64): which seed users do the failed tests log in as?

Asked through our own read-only MCP server (tools/shopflow_db_server.py). The answer is a
FACT for Step 8, applied in code by analysis.guard.data_guard; it is not shown to the model.
"""

import re
from collections.abc import Iterable, Sequence

from agentic_qa.state import GeneratedScript, SeedFact
from agentic_qa.tools.mcp_client import ToolCaller, loads

# loginPage.login('standard_user', demoPassword) -> standard_user (the POM's login action)
_LOGIN_USER = re.compile(r"""\.login\(\s*(['"])([\w.@-]{1,64})\1""")


def usernames_in(scripts: Iterable[GeneratedScript], test_ids: Iterable[str]) -> list[str]:
    wanted = set(test_ids)
    names: list[str] = []
    for s in scripts:
        if wanted & set(s.scenario_ids):
            names += [m.group(2) for m in _LOGIN_USER.finditer(s.code)]
    return sorted(set(names))


def users_of(script_code: str) -> set[str]:
    return {m.group(2) for m in _LOGIN_USER.finditer(script_code)}


async def seed_facts(db: ToolCaller, usernames: Sequence[str]) -> tuple[SeedFact, ...]:
    facts: list[SeedFact] = []
    for name in usernames:
        answer = loads(await db.call("user_exists", {"username": name}))
        if isinstance(answer, dict) and isinstance(answer.get("exists"), bool):
            facts.append(
                SeedFact(username=name, exists=answer["exists"], locked=answer.get("locked"))
            )
    return tuple(facts)
