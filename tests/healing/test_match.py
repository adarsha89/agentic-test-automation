from agentic_qa.healing.locate import locate
from agentic_qa.healing.match import Discovered, clear_winner, rank, similarity
from agentic_qa.state import TestOutcome
from tests.data.healing import BADGE, LOGIN_CLICK, LOGIN_V2, PAGES, PRODUCTS_V2, SCRIPTS
from tests.fakes import LOGIN_PAGE, PRODUCTS_PAGE

OLD_PAGES = (LOGIN_PAGE, PRODUCTS_PAGE)
DISCOVERED = [
    Discovered(test_id="products-link", text="Products"),
    Discovered(test_id="cart-link", text="Cart 1"),
    Discovered(test_id="basket-count", text="1"),
    Discovered(test_id="price-mug", text="$9.99"),
]


def test_similarity() -> None:
    assert similarity("Add Coffee Mug to cart", "Add Coffee Mug to basket") == 4 / 6
    assert similarity("Login", "Sign in") == 0.0


def test_a_renamed_button_with_no_shared_word_needs_the_model() -> None:
    ranked = rank(locate(LOGIN_CLICK, SCRIPTS, PAGES), LOGIN_V2, [], OLD_PAGES)
    assert ranked[0].target.name == "Sign in"  # the only clickable node: role + container
    assert all(s.target.role in {"button", "link"} for s in ranked)  # action filter: click
    assert clear_winner(ranked) is None  # no content signal: the model confirms (D41)


def test_a_reworded_button_in_its_card_is_a_clear_winner() -> None:
    page = PAGES[1]
    line = next(
        i for i, text in enumerate(page.code.splitlines(), 1) if "addCoffeeMug.click" in text
    )
    outcome = TestOutcome(
        test_id="SC-2",
        status="failed",
        duration_ms=1,
        error="  - waiting for getByRole('button', "
        "{ name: 'Add Coffee Mug to cart', exact: true })",
        error_location=f"pages/products.page.ts:{line}",
    )
    page_now = PRODUCTS_V2.replace("Remove Coffee Mug from basket", "Add Coffee Mug to basket")
    ranked = rank(locate(outcome, SCRIPTS, PAGES), page_now, [], OLD_PAGES)
    winner = clear_winner(ranked)
    assert winner is not None and winner.name == "Add Coffee Mug to basket"
    assert winner.container == ("article", "Coffee Mug")


def test_a_renamed_test_id_is_found_by_the_asserted_value() -> None:
    ranked = rank(locate(BADGE, SCRIPTS, PAGES), PRODUCTS_V2, DISCOVERED, OLD_PAGES)
    winner = clear_winner(ranked)
    assert winner is not None and winner.test_id == "basket-count"
