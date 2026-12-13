"""D99: an assertion is repaired only when the snapshot proves the page shows the state."""

import pytest

from agentic_qa.analysis.facts import page_snapshot
from agentic_qa.healing.assertions import apply_fix, find_fix
from agentic_qa.state import TestOutcome
from tests.data.assertions import LABELS, SORT_PAGES, combobox, mismatch, spec

SELECT = "  await inventoryPage.selectSort('Name (Z to A)');\n"
LIST = ", ".join(f"'{label}'" for label in LABELS)
BOX = "inventoryPage.sortBy"


def _fix(body: str, page: str, outcome: TestOutcome, scenario: str = ""):  # type: ignore[no-untyped-def]
    return find_fix(outcome, [spec(body)], SORT_PAGES, page_snapshot(page), scenario)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (f"{BOX}).toHaveValue('Name (Z to A)');", f"{BOX}).toHaveValue('name_desc');"),
        # a guessed value: the option the test chose is the selected one
        (f"{BOX}).toHaveValue('za');", f"{BOX}).toHaveValue('name_desc');"),
        (
            f"{BOX}).toHaveText('Name (Z to A)');",
            f"{BOX}.getByRole('option', {{ selected: true }})).toHaveText('Name (Z to A)');",
        ),
        (
            f"{BOX}).toHaveText(\n    [{LIST}],\n    {{ useInnerText: true }}\n  );",
            f"{BOX}.getByRole('option')).toHaveText([{LIST}]);",
        ),
    ],
)
def test_the_snapshot_proves_the_repair(old: str, new: str) -> None:
    body = f"{SELECT}  await expect({old}\n"
    fix = _fix(body, combobox("Name (Z to A)"), mismatch(8, "x", "name_desc"))
    assert fix is not None
    script = spec(body)
    assert apply_fix(script, fix).code == script.code.replace(f"expect({old}", f"expect({new}")


@pytest.mark.parametrize(
    ("assertion", "page"),
    [
        # PRODUCT BUGS: the page does not show the expected state
        (f"{BOX}).toHaveValue('Name (Z to A)');", combobox("Name (A to Z)")),
        (f"{BOX}).toHaveValue('za');", combobox("Name (A to Z)")),
        (f"{BOX}).toHaveText('Name (Z to A)');", combobox("Name (A to Z)")),
        (f"{BOX}).toHaveText([{LIST}]);", combobox("Name (Z to A)", LABELS[:3])),
        (f"{BOX}).toHaveText([{LIST}]);", combobox("Name (Z to A)", LABELS[::-1])),
        # not a whole, literal, positive assertion on the element: a human looks
        (f"{BOX}).not.toHaveValue('Name (Z to A)');", combobox("Name (Z to A)")),
        (f"{BOX}.first()).toHaveValue('Name (Z to A)');", combobox("Name (Z to A)")),
        (f"{BOX}).toHaveValue(/Name/);", combobox("Name (Z to A)")),
        (f"{BOX}).toHaveValue('Name (Z to A)');", ""),  # no snapshot, no proof
    ],
)
def test_without_proof_there_is_no_repair(assertion: str, page: str) -> None:
    body = f"{SELECT}  await expect({assertion}\n"
    assert _fix(body, page, mismatch(8, "x", "name_asc")) is None


def test_a_value_the_scenario_names_is_never_replaced() -> None:
    body = f"{SELECT}  await expect({BOX}).toHaveValue('za');\n"
    page = combobox("Name (Z to A)")
    assert _fix(body, page, mismatch(8, "za", "name_desc"), "the box has the value za") is None


def test_a_missing_element_is_not_an_assertion_repair() -> None:
    body = f"{SELECT}  await expect({BOX}).toHaveValue('Name (Z to A)');\n"
    gone = mismatch(8, "x", "y").model_copy(update={"error": "Error: element(s) not found"})
    assert _fix(body, combobox("Name (Z to A)"), gone) is None


def test_a_text_field_has_a_value_not_a_text() -> None:
    body = "  await expect(loginPage.username).toHaveText('abc');\n"
    page = '```yaml\n- textbox "Username": abc\n```\n'
    fix = _fix(body, page, mismatch(7, "abc", ""))
    assert fix is not None and fix.new == "  await expect(loginPage.username).toHaveValue('abc');"
    other = '```yaml\n- textbox "Username": xyz\n```\n'
    assert _fix(body, other, mismatch(7, "abc", "")) is None
