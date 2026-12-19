"""Every test carries its story as a Playwright tag (2026-12-17)."""

import pytest

from agentic_qa.automation.tags import has_tag, story_tag


@pytest.mark.parametrize(
    ("story", "tag"),
    [
        ("SHOP-11", "@SHOP-11"),
        ("run-1a2b3c4d", "@run-1a2b3c4d"),
        ("KAN 7 / x", "@KAN-7-x"),
        ("", "@story"),
    ],
)
def test_a_story_id_becomes_a_tag_without_spaces(story: str, tag: str) -> None:
    assert story_tag(story) == tag


@pytest.mark.parametrize(
    "code",
    [
        "test('SC-1: x', { tag: '@SHOP-11' }, async () => {});",
        'test("SC-1: x", {tag:"@SHOP-11"}, async () => {});',
        "test('SC-1: x', { tag: ['@smoke', '@SHOP-11'] }, async () => {});",
        "test('SC-1: x', {\n  tag: [\n    '@SHOP-11',\n  ],\n}, async () => {});",
    ],
)
def test_the_tag_option_is_found(code: str) -> None:
    assert has_tag(code, "@SHOP-11")


@pytest.mark.parametrize(
    "code",
    [
        "test('SC-1: x', async () => {});",
        "test('SC-1: x @SHOP-11', async () => {});",  # a title tag: not the option asked for
        "test('SC-1: x', { tag: '@SHOP-111' }, async () => {});",
        "// tag: '@SHOP-1'\ntest('SC-1: x', { tag: '@SHOP-1' }, async () => {});",
    ],
)
def test_another_or_no_tag_is_not_the_story_tag(code: str) -> None:
    assert not has_tag(code, "@SHOP-11")
