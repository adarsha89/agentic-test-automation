"""D116: test.fail() marks, written by code and checked in files a model wrote."""

import pytest

from agentic_qa.automation.expected_failures import mark, mark_line, mark_problems, marks, reason

BUGS = {"SC-1": "KAN-50"}
LINE = mark_line("SC-1", "KAN-50")
CODE = """import { test } from './fixtures';

test('SC-1: price', { tag: '@S' }, async ({ page }) => {
  // the price
  await page.goto('/');
});

test('SC-10: other', async () => {
  await go();
});
"""


def test_the_mark_is_the_first_line_of_that_test_only() -> None:
    out = mark(CODE, BUGS)
    assert out == CODE.replace("=> {\n  // the price", f"=> {{\n  {LINE}\n  // the price")
    assert marks(out).first == {reason("SC-1", "KAN-50"): 1} == marks(out).all
    assert mark(CODE, {}) == CODE == mark(CODE, {"SC-7": "KAN-1"})


def test_a_repo_file_with_the_mark_in_its_test_is_right() -> None:
    old = "test('a', async () => {\n  test.fail(true, 'theirs');\n});\n"
    new = old + f"test('price', async () => {{\n  {LINE}\n  await go();\n}});\n"
    assert mark_problems(old, new, BUGS) == ({"SC-1"}, [])


@pytest.mark.parametrize(
    "body",
    [
        f"await go();\n  {LINE}",  # not first
        LINE.replace("true", "false"),  # never applies
        LINE.replace("KAN-50", "KAN-51"),
        "test.fail();",
        f"{LINE}\n  {LINE}",
    ],
)
def test_a_wrong_or_extra_mark_is_a_problem(body: str) -> None:
    done, wrong = mark_problems("", f"test('p', async () => {{\n  {body}\n}});\n", BUGS)
    assert not done and wrong


def test_no_mark_at_all_marks_nothing() -> None:
    assert mark_problems("", CODE, BUGS) == (set(), [])  # repo_change_problems asks for it
