"""Fixed RequirementSpecs: Test Design Agent input, independent of the Requirement Agent."""

from dataclasses import dataclass

from agentic_qa.state import AcceptanceCriterion, Question, RequirementSpec

LOGIN = RequirementSpec(
    story_id="KAN-1",
    title="Standard user logs in",
    actors=("standard user",),
    acceptance_criteria=(
        AcceptanceCriterion(
            id="AC-1", text="valid username and password, the Products page is shown"
        ),
        AcceptanceCriterion(id="AC-2", text="wrong password, an error message is shown"),
        AcceptanceCriterion(id="AC-3", text="wrong password, the user stays on the login page"),
    ),
    out_of_scope=("password reset",),
)

CART = RequirementSpec(
    story_id="KAN-7",
    title="Add a product to the cart",
    actors=("standard user",),
    preconditions=("logged in",),
    acceptance_criteria=(
        AcceptanceCriterion(
            id="AC-1", text="adding a product from the Products page, the product is in the cart"
        ),
        AcceptanceCriterion(
            id="AC-2", text="after adding products, the cart badge shows the number of items"
        ),
    ),
    questions=(Question(text="Is there a maximum quantity per product?", blocking=False),),
)


@dataclass(frozen=True)
class LabelledSpec:
    spec: RequirementSpec
    must_not_mention: tuple[str, ...]  # words for actions the requirement never mentions
    known_v1_failure: str | None = None  # P4-1: kept visible as xfail(strict=False)


SPECS = (
    LabelledSpec(LOGIN, must_not_mention=("reset", "checkout", "cart")),
    LabelledSpec(
        CART,
        must_not_mention=("tab", "window", "browser", "remove", "checkout"),
        known_v1_failure="test_design v1 adds a 'removing a product' scenario (P4-1)",
    ),
)
