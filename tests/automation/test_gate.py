"""The Step 6 gate. The Python checks and the listing parser are pure; the Node stages run
the REAL pinned tsc / eslint / playwright on files in a throwaway sandbox folder (local,
offline, a few seconds). Only the timeout is simulated."""

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pytest_mock import MockerFixture

from agentic_qa.automation.gate import (
    BIN,
    PASSED,
    _env,
    listing_problems,
    pom_problems,
    run_gate,
    script_problems,
)
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.state import GeneratedPage, GeneratedScript
from tests.data.generated_specs import BAD_PAGE, ESLINT_BAD, GOOD_SC1, GOOD_SC2, PAGES, TSC_BAD


def _script(code: str, sid: str = "SC-1") -> GeneratedScript:
    return GeneratedScript(path=f"{sid.lower()}.spec.ts", scenario_ids=(sid,), code=code)


def _gate(settings: Settings, scripts: Sequence[GeneratedScript]) -> Any:
    folder = run_dir(settings, "gate")
    write_scripts(folder, scripts, PAGES)
    return run_gate(folder, scripts, settings)


# ---- Python checks (pure) ------------------------------------------------------------


def test_a_good_spec_has_no_problems() -> None:
    assert script_problems(_script(GOOD_SC1), "s3cret-demo") == []


def test_a_page_object_that_does_not_exist_is_named() -> None:
    code = GOOD_SC1.replace("import {", "// authenticatedPage\nimport {", 1)
    code = code.replace("{ page, loginPage,", "{ page, authenticatedPage,")
    models = [p.model.model_dump() for p in PAGES]
    found = pom_problems(_script(code), models)
    missing = next(p for p in found if p.rule == "pom-page")
    assert "no page object for 'authenticatedPage': use one of loginPage, productsPage" in (
        missing.message
    )
    assert "async (" in code.splitlines()[missing.line - 1]  # not the comment
    assert pom_problems(_script(GOOD_SC1), models) == []


def test_a_locator_in_the_spec_is_refused_with_its_line() -> None:
    code = GOOD_SC1.replace("loginPage.goto()", "page.getByLabel('Username').click()")
    (problem,) = script_problems(_script(code), "s3cret-demo")
    assert "in the spec (line 4); an element or page that has none needs one in pages" in problem


def test_texts_that_mention_from_or_import_are_no_imports() -> None:
    code = GOOD_SC1.replace(
        "await expect(page).toHaveURL(/inventory/);",
        "await expect(page).toHaveURL(/inventory/);\n"
        "  await expect(loginPage.errorMessage).toHaveText('Shipped from Berlin');\n"
        "  await expect(loginPage.errorMessage).toHaveText(\"Import from 'x' failed\");",
    )
    assert code != GOOD_SC1
    assert script_problems(_script(code), "s3cret-demo") == []


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (GOOD_SC1 + GOOD_SC1.split("\n", 1)[1], "exactly one test"),
        (GOOD_SC1.replace("'SC-1: ", "'SC-2: "), "must start with 'SC-1: '"),
        (GOOD_SC1.replace("'SC-1: ", "'SC-1 "), "must start with 'SC-1: '"),
        (GOOD_SC1.replace("/inventory/", "'http://127.0.0.1:8000/inventory'"), "relative URLs"),
        (GOOD_SC1.replace("loginPage.goto()", "page.goto('file:///etc/passwd')"), "relative URLs"),
        (
            GOOD_SC1.replace(", credentials.standard.password)", ", 's3cret-demo')"),
            "never write a password",
        ),
        (
            GOOD_SC1.replace(", credentials.standard.password)", ", '{{secret:standard}}')"),
            "never write",
        ),
        # SHOP-7, 2026-12-11: tsc said only TS2307 and the retry sent the same import again
        (
            GOOD_SC1.replace(
                "import { expect, test } from './fixtures';",
                "import { expect, test } from './fixtures';\nimport { env } from '../config/env';",
            ),
            "imports '../config/env'; import only test and expect from './fixtures'",
        ),
        (GOOD_SC1.replace("'./fixtures'", "'@playwright/test'"), "imports '@playwright/test'"),
        (GOOD_SC1.replace("'./fixtures'", '"./fixtures.ts"'), "imports './fixtures.ts'"),
        ("import './setup';\n" + GOOD_SC1, "imports './setup'"),
        ("export * from '../e2e/fixtures';\n" + GOOD_SC1, "imports '../e2e/fixtures'"),
        (GOOD_SC1 + "\nconst fs = require('fs');\n", "imports 'fs'"),
        (GOOD_SC1 + "\nconst m = await import(`../pages/x`);\n", "imports '../pages/x'"),
    ],
)
def test_python_checks(code: str, message: str) -> None:
    problems = script_problems(_script(code), "s3cret-demo")
    assert len(problems) == 1 and message in problems[0]
    assert problems[0].startswith("sc-1.spec.ts: ")


def test_an_empty_secret_is_not_matched_everywhere() -> None:
    assert script_problems(_script(GOOD_SC1), "") == []


# ---- listing parser (pure) -------------------------------------------------------------


def _report(*specs: tuple[str, list[str]], errors: list[str] | None = None) -> dict[str, Any]:
    suites = [{"file": f"sandbox/x/{f}", "specs": [{"title": t} for t in ts]} for f, ts in specs]
    return {"suites": suites, "errors": [{"message": e} for e in errors or []]}


def test_listing_matches_one_test_per_scenario() -> None:
    scripts = [_script(GOOD_SC1), _script(GOOD_SC2, "SC-2")]
    report = _report(("sc-1.spec.ts", ["SC-1: a"]), ("sc-2.spec.ts", ["SC-2: b"]))
    assert listing_problems(report, scripts) == []


def test_listing_problems() -> None:
    scripts = [_script(GOOD_SC1), _script(GOOD_SC2, "SC-2")]
    report = _report(("sc-1.spec.ts", ["SC-1: a", "SC-1: b"]), errors=["SyntaxError in sc-2"])
    assert listing_problems(report, scripts) == [
        "SyntaxError in sc-2",
        "sc-1.spec.ts: Playwright found 2 tests, expected 1",
        "sc-2.spec.ts: Playwright found 0 tests, expected 1",
    ]


# ---- real Node toolchain ---------------------------------------------------------------


def test_good_specs_pass_every_stage(sandbox_settings: Settings) -> None:
    assert _gate(sandbox_settings, [_script(GOOD_SC1), _script(GOOD_SC2, "SC-2")]) == PASSED


def test_a_page_object_with_a_fixed_option_passes_every_stage(
    sandbox_settings: Settings,
) -> None:
    # D96: selectOption('<label>') rendered from ActionStep.option compiles and lints
    from agentic_qa.automation.pages import to_generated
    from agentic_qa.state import PageModel
    from tests.data.generated_specs import LOGIN_PAGE_DATA, PRODUCTS_PAGE_DATA

    sort = {
        "name": "sortSelect",
        "locator": {"target": {"role": "combobox", "name": "Sort by"}},
    }
    products = {
        **PRODUCTS_PAGE_DATA,
        "elements": [*PRODUCTS_PAGE_DATA["elements"], sort],
        "actions": [
            {
                "name": "sortByPriceLowToHigh",
                "steps": [
                    {
                        "element": "sortSelect",
                        "op": "select_option",
                        "option": "Price (low to high)",
                    }
                ],
            }
        ],
    }
    pages = tuple(to_generated([PageModel.model_validate(d) for d in (LOGIN_PAGE_DATA, products)]))
    spec = GOOD_SC1.replace(
        "  await expect(productsPage.heading).toBeVisible();",
        "  await productsPage.sortByPriceLowToHigh();\n"
        "  await expect(productsPage.heading).toBeVisible();",
    )
    folder = run_dir(sandbox_settings, "gate")
    scripts = [_script(spec)]
    write_scripts(folder, scripts, pages)
    assert (
        "selectOption('Price (low to high)')" in (folder / "pages" / "products.page.ts").read_text()
    )
    assert run_gate(folder, scripts, sandbox_settings) == PASSED


def test_the_python_stage_stops_before_any_subprocess(
    sandbox_settings: Settings, mocker: MockerFixture
) -> None:
    run = mocker.patch("agentic_qa.automation.gate.subprocess.run")
    code = GOOD_SC1.replace(", credentials.standard.password)", ", 's3cret-demo')")
    result = _gate(sandbox_settings, [_script(code)])
    assert (result.ok, result.stage) == (False, "checks")
    run.assert_not_called()


def test_a_type_error_fails_at_tsc_with_a_short_relative_message(
    sandbox_settings: Settings,
) -> None:
    result = _gate(sandbox_settings, [_script(TSC_BAD)])
    assert (result.ok, result.stage) == (False, "tsc")
    assert "sc-1.spec.ts" in result.errors and "toHaveURl" in result.errors
    assert str(PROJECT_ROOT) not in result.errors  # no absolute paths go to the model


def test_eslint_failure_stops_the_gate(sandbox_settings: Settings) -> None:
    spec, _ = ESLINT_BAD["evaluate"]
    result = _gate(sandbox_settings, [_script(spec)])
    assert (result.ok, result.stage) == (False, "eslint")
    assert "Not allowed in generated tests" in result.errors


def test_eslint_strict_block_rejects_every_banned_pattern(sandbox_settings: Settings) -> None:
    """One ESLint run over all bad specs; each file must be rejected by ITS rule."""
    folder = run_dir(sandbox_settings, "eslint")
    names = {f"bad-{name}.spec.ts": rule for name, (_, rule) in ESLINT_BAD.items()}
    scripts = [
        GeneratedScript(path=f"bad-{name}.spec.ts", scenario_ids=("SC-1",), code=code)
        for name, (code, _) in ESLINT_BAD.items()
    ]
    unused_fixture = GOOD_SC2.replace("({ page, loginPage })", "({ page, loginPage, credentials })")
    assert unused_fixture != GOOD_SC2
    bad_page = GeneratedPage(path="pages/bad.page.ts", model=PAGES[0].model, code=BAD_PAGE)
    write_scripts(
        folder,
        [*scripts, _script(GOOD_SC1), _script(unused_fixture, "SC-2")],
        [*PAGES, bad_page],
    )
    done = subprocess.run(  # noqa: S603
        [str(BIN / "eslint"), "--format", "json", str(folder)],
        cwd=PROJECT_ROOT,
        env=_env(folder),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    rules = {
        Path(r["filePath"]).name: {m["ruleId"] for m in r["messages"] if m["severity"] == 2}
        for r in json.loads(done.stdout)
    }
    assert rules["sc-1.spec.ts"] == set()  # the good spec stays clean next to them
    assert rules["sc-2.spec.ts"] == set()  # an unused fixture parameter is allowed
    assert rules["fixtures.ts"] == set()  # code-written fixtures are outside the strict block
    assert rules["login.page.ts"] == set()  # rendered page objects are clean
    assert rules["products.page.ts"] == set()
    assert rules["bad.page.ts"] == {"no-restricted-syntax"}  # expect + a value import
    for name, rule in names.items():
        assert rule in rules[name], f"{name}: expected {rule}, got {rules[name]}"


def test_the_list_stage_checks_what_playwright_really_collected(
    sandbox_settings: Settings, mocker: MockerFixture
) -> None:
    # tsc and eslint pass; only the collected title is wrong. Skip the Python stage (it would
    # catch the title first) to prove the list stage checks it again from Playwright's view.
    mocker.patch("agentic_qa.automation.gate._script_problems", return_value=[])
    result = _gate(sandbox_settings, [_script(GOOD_SC1.replace("'SC-1: ", "'SC-9: "))])
    assert (result.ok, result.stage) == (False, "list")
    assert "sc-1.spec.ts: test title 'SC-9: valid login" in result.errors


def test_a_hung_tool_times_out(sandbox_settings: Settings, mocker: MockerFixture) -> None:
    mocker.patch(
        "agentic_qa.automation.gate.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="tsc", timeout=60),
    )
    result = _gate(sandbox_settings, [_script(GOOD_SC1)])
    assert (result.ok, result.stage) == (False, "tsc")
    assert result.errors == f"tsc: timed out after {sandbox_settings.gate_timeout_s} s"


def test_gate_subprocesses_get_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "leak")
    monkeypatch.setenv("APP_TARGET_USERS", "leak")
    env = _env(Path("/x"))
    assert set(env) == {"PATH", "HOME", "E2E_GENERATED_DIR", "NO_COLOR"}


# ---- SHOP-11 (2026-12-17): problems are placed, ESLint fixes what it can -------------------


def test_an_unused_variable_is_placed_with_its_rule_and_docs(sandbox_settings: Settings) -> None:
    spec = GOOD_SC1.replace(
        "  await loginPage.goto();\n",
        "  await loginPage.goto();\n  const names = await loginPage.username.allTextContents();\n",
    )
    result = _gate(sandbox_settings, [_script(spec), _script(GOOD_SC2, "SC-2")])
    assert (result.ok, result.stage) == (False, "eslint")
    assert result.failing_specs() == frozenset({"sc-1.spec.ts"})  # only this spec goes back
    (problem,) = result.problems
    assert problem.rule == "@typescript-eslint/no-unused-vars"
    assert spec.splitlines()[problem.line - 1].strip().startswith("const names")
    assert problem.docs.startswith("https://typescript-eslint.io/rules/no-unused-vars")
    assert "'names' is assigned a value but never used" in result.errors
    assert str(PROJECT_ROOT) not in result.errors


def test_eslint_fixes_a_read_then_compared_value_and_returns_the_code(
    sandbox_settings: Settings,
) -> None:
    spec = GOOD_SC1.replace(
        "  await expect(productsPage.heading).toBeVisible();",
        "  expect(await productsPage.heading.textContent()).toBe('Products');",
    )
    assert spec != GOOD_SC1
    result = _gate(sandbox_settings, [_script(spec)])
    assert (result.ok, result.stage) == (True, "passed")
    ((path, code),) = result.fixed
    assert path == "sc-1.spec.ts"
    assert "await expect(productsPage.heading).toHaveText('Products');" in code
    folder = run_dir(sandbox_settings, "gate")
    assert (folder / path).read_text() == code  # on disk as gated


def test_a_type_error_is_placed(sandbox_settings: Settings) -> None:
    result = _gate(sandbox_settings, [_script(TSC_BAD)])
    (problem,) = result.problems
    assert (problem.file, problem.rule) == ("sc-1.spec.ts", "TS2551")
    assert "toHaveURl" in TSC_BAD.splitlines()[problem.line - 1]
    assert result.failing_specs() == frozenset({"sc-1.spec.ts"})


def test_tsc_problems_outside_the_run_folder_are_not_placed() -> None:
    from agentic_qa.automation.gate import tsc_problems

    folder = PROJECT_ROOT / "sandbox" / "x"
    out = (
        "sandbox/x/sc-1.spec.ts(3,5): error TS2304: Cannot find name 'a'.\n"
        "e2e/fixtures/index.ts(1,1): error TS1005: ';' expected.\n"
        "  a continuation line\n"
    )
    found = tsc_problems(out, folder)
    assert [(p.file, p.line, p.rule) for p in found] == [
        ("sc-1.spec.ts", 3, "TS2304"),
        ("", 1, "TS1005"),
    ]


# ---- the story tag (2026-12-17) --------------------------------------------------------------


def _tagged(code: str, tag: str = "@KAN-1") -> GeneratedScript:
    return GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=code, tag=tag)


TAGGED_SC1 = GOOD_SC1.replace("async ({", "{ tag: '@KAN-1' }, async ({", 1)


def test_a_spec_without_its_story_tag_is_sent_back() -> None:
    (problem,) = script_problems(_tagged(GOOD_SC1), "s3cret-demo")
    assert problem == (
        "sc-1.spec.ts: tag the test with its story: "
        "test('SC-1: …', { tag: '@KAN-1' }, async ({ page }) => { … })"
    )
    assert script_problems(_tagged(TAGGED_SC1), "s3cret-demo") == []
    assert script_problems(_script(GOOD_SC1), "s3cret-demo") == []  # no tag asked: none needed


def test_a_tagged_spec_passes_every_stage(sandbox_settings: Settings) -> None:
    assert _gate(sandbox_settings, [_tagged(TAGGED_SC1)]) == PASSED


def test_playwright_must_see_the_tag(sandbox_settings: Settings, mocker: MockerFixture) -> None:
    # the Python check fooled (a tag in a comment, say): Playwright's listing still decides
    mocker.patch("agentic_qa.automation.gate._script_problems", return_value=[])
    result = _gate(sandbox_settings, [_tagged(GOOD_SC1)])
    assert (result.ok, result.stage) == (False, "list")
    assert "sc-1.spec.ts: Playwright sees no @KAN-1 tag" in result.errors
    assert result.failing_specs() == frozenset({"sc-1.spec.ts"})  # a repair, not a redraft
