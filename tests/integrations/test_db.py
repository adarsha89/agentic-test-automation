from agentic_qa.analysis.guard import data_guard
from agentic_qa.integrations.db import seed_facts, usernames_in, users_of
from agentic_qa.state import FailureDiagnosis, SeedFact
from agentic_qa.tools.mcp_servers import DB_TOOLS
from tests.integrations.data import SCRIPTS
from tests.integrations.fakes import FakeCaller

USERS = {"standard": "standard_user", "locked": "locked_out_user"}


def test_login_users_of_the_failed_tests_only() -> None:
    assert usernames_in(SCRIPTS, ["SC-2"], USERS) == ["locked_out_user"]
    assert usernames_in(SCRIPTS, ["SC-1", "SC-2"], USERS) == ["locked_out_user", "standard_user"]
    assert usernames_in(SCRIPTS, [], USERS) == []
    assert users_of("await loginPage.login(`x`, p)", USERS) == set()  # template literals: not data

    assert users_of("credentials.ghost.username", USERS) == {"ghost"}  # nobody has it


async def test_facts_come_from_the_db_tool() -> None:
    db = FakeCaller(
        DB_TOOLS,
        user_exists=[
            {"username": "standard_usr", "exists": False, "locked": None},
            {"error": "unexpected"},
        ],
    )
    facts = await seed_facts(db, ["standard_usr", "x"])
    assert facts == (SeedFact(username="standard_usr", exists=False),)  # bad answer dropped


MISSING = (SeedFact(username="standard_usr", exists=False),)


def _d(category: str) -> FailureDiagnosis:
    return FailureDiagnosis.model_validate(
        {"test_id": "SC-1", "category": category, "root_cause": "r", "confidence": 0.9}
    )


def test_a_positive_test_with_a_missing_user_is_test_data() -> None:
    out = data_guard(_d("product_bug"), MISSING, {"standard_usr"}, "positive")
    assert out.category == "test_data" and out.model_category == "product_bug"
    assert "'standard_usr' is not in the seed data" in out.root_cause
    assert not out.healable


def test_the_data_fact_changes_nothing_else() -> None:
    d = _d("locator_issue")
    assert data_guard(d, MISSING, {"standard_usr"}, "negative") is d  # missing on purpose
    assert data_guard(d, MISSING, {"standard_user"}, "positive") is d  # another user
    assert data_guard(d, (), {"standard_usr"}, "positive") is d  # no facts (11c off)
    t = _d("test_data")
    assert data_guard(t, MISSING, {"standard_usr"}, "positive") is t
