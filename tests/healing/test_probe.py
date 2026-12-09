from pathlib import Path

import pytest

from agentic_qa.config import Settings
from agentic_qa.healing.probe import (
    ANNOTATION,
    ProbeError,
    annotation,
    counts,
    discovered,
    healing_dir,
    probe_fixtures,
    write_copy,
)
from tests.data.healing import PAGES, SCRIPTS


def test_the_probe_counts_code_rendered_locators_after_the_test() -> None:
    text = probe_fixtures(["page.getByTestId('basket-count')"], discover=False)
    assert "c0: await page.getByTestId('basket-count').count()," in text
    assert text.index("await use();") < text.index(".count()")  # teardown: after the failure
    assert "if (testInfo.status === testInfo.expectedStatus) return;" in text
    assert "getByTestId(/.+/)" not in text
    assert "getByTestId(/.+/)" in probe_fixtures([], discover=True)


def test_annotation_round_trip() -> None:
    data = {
        "found": [{"testId": "basket-count", "text": "1", "title": ""}, {"testId": ""}],
        "counts": {"c0": 1, "c1": "x"},
    }
    report = {
        "suites": [
            {
                "suites": [
                    {
                        "specs": [
                            {
                                "tests": [
                                    {
                                        "results": [
                                            {
                                                "annotations": [
                                                    {
                                                        "type": ANNOTATION,
                                                        "description": __import__("json").dumps(
                                                            data
                                                        ),
                                                    }
                                                ]
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        ]
    }
    got = annotation(report)
    assert got == data
    assert [d.test_id for d in discovered(data)] == ["basket-count"]
    assert counts(data, ["a", "b"]) == {"a": 1}  # a non-number is dropped
    assert annotation({"suites": []}) is None


def test_healing_folders_stay_in_the_sandbox(sandbox_settings: Settings) -> None:
    folder = healing_dir(sandbox_settings, "run1", "SC-1", "count")
    assert folder.parts[-4:] == ("healing", "run1", "sc-1", "count")
    with pytest.raises(ProbeError):
        healing_dir(sandbox_settings, "run1", "../x", "count")


def test_the_copy_keeps_specs_and_pages_and_swaps_the_fixtures(tmp_path: Path) -> None:
    write_copy(tmp_path / "c", SCRIPTS[:1], PAGES, "// probe\n")
    copy = tmp_path / "c"
    assert (copy / "sc-1.spec.ts").read_text() == SCRIPTS[0].code
    assert not (copy / "sc-2.spec.ts").exists()
    assert (copy / "pages" / "login.page.ts").read_text() == PAGES[0].code
    assert (copy / "fixtures.ts").read_text() == "// probe\n"
    assert "base.extend" in (copy / "run-fixtures.ts").read_text()
