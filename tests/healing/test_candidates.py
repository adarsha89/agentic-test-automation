from agentic_qa.healing.candidates import Candidate, candidates, choose
from agentic_qa.healing.match import Discovered, Target
from agentic_qa.state import Locator, LocatorSpec

BUTTON = Target(ref="n40", role="button", name="Add to basket", container=("article", "Coffee Mug"))


def test_role_first_then_a_scoped_refinement_on_the_same_rung() -> None:
    rendered = [c.rendered for c in candidates(BUTTON, [])]
    assert rendered == [
        "page.getByRole('button', { name: 'Add to basket', exact: true })",
        "page.getByRole('article', { name: 'Coffee Mug', exact: true })"
        ".getByRole('button', { name: 'Add to basket', exact: true })",
    ]


def test_a_test_id_element_offers_text_and_test_id() -> None:
    badge = Target(ref="t2", role="", text="1", test_id="basket-count")
    assert [c.strategy for c in candidates(badge, [])] == ["text", "test_id"]


def test_an_aria_node_gets_the_test_id_the_probe_found_on_it() -> None:
    heading = Target(ref="n3", role="heading", name="Thank you")
    found = [Discovered(test_id="complete-header", text="Thank you")]
    assert [c.strategy for c in candidates(heading, found)] == ["role", "text", "test_id"]


def _c(loc: Locator, *, refined: bool = False) -> Candidate:
    within = Locator(role="article", name="Mug") if refined else None
    return Candidate(LocatorSpec(target=loc, within=within), refined=refined)


ROLE = _c(Locator(role="button", name="Go"))
ROLE_SCOPED = _c(Locator(role="button", name="Go"), refined=True)
TEXT = _c(Locator(text="1"))
TEST_ID = _c(Locator(test_id="basket-count"))
ALL = [ROLE, ROLE_SCOPED, TEXT, TEST_ID]


def _counts(**by: int) -> dict[str, int]:
    named = {"role": ROLE, "scoped": ROLE_SCOPED, "text": TEXT, "test_id": TEST_ID}
    return {named[k].rendered: v for k, v in by.items()}


def test_same_strategy_wins_when_unique() -> None:
    assert choose(ALL, _counts(role=1, text=1, test_id=1), "test_id") is TEST_ID


def test_else_the_best_rank_then_the_least_refined() -> None:
    assert choose(ALL, _counts(role=6, scoped=1, text=1, test_id=1), "label") is ROLE_SCOPED
    assert choose(ALL, _counts(role=1, scoped=1), "label") is ROLE
    assert choose(ALL, _counts(role=6, scoped=1), "test_id") is ROLE_SCOPED


def test_nothing_unique_means_no_patch() -> None:
    assert choose(ALL, _counts(role=6, scoped=0, text=3, test_id=0), "role") is None
