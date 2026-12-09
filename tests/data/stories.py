"""Labelled stories for the Requirement Agent integration test (real local model)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelledStory:
    story_id: str
    story: str
    must_cover: tuple[tuple[str, ...], ...]  # each group: all words in ONE criterion
    must_not_mention: tuple[str, ...] = ()  # words the story never says (invented scope)


STORIES = (
    LabelledStory(
        "KAN-1",
        "As a standard user I can log in with my username and password and then see the "
        "Products page. A wrong password shows an error message and I stay on the login page.",
        must_cover=(("products",), ("wrong", "password"), ("error",)),
        must_not_mention=("checkout", "cart"),
    ),
    LabelledStory(
        "KAN-7",
        "As a logged-in standard user I can add a product to my cart from the Products page, "
        "and the cart badge shows how many items are in my cart.",
        must_cover=(("add", "cart"), ("badge",)),
        must_not_mention=("checkout", "payment"),
    ),
    LabelledStory(
        "KAN-12",
        "As a logged-in user I can log out from the menu. After logging out I see the login "
        "page, and opening the Products page again sends me back to the login page.",
        must_cover=(("log", "out"), ("login",), ("products",)),
        must_not_mention=("checkout", "payment"),
    ),
)
