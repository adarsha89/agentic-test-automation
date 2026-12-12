"""--repo-tests (D87-D89): copy, wrap, list, select, manifest. No Node, no browser."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_qa.automation_repo.suite import (
    WRAPPER_MARK,
    SuiteError,
    copy_run,
    importers,
    listed_tests,
    make_copy,
    manifest,
    matches,
    page_files,
    select_tests,
    spec_path,
    suite_files,
    verify_manifest,
)
from agentic_qa.state import RepoSuite, RepoTest
from tests.automation_repo.conftest import Origin

DATA = Path(__file__).parents[1] / "data" / "repo_runs"
LISTED = json.loads((DATA / "list.json").read_text())
LOGIN_TEST = "login-spec-shopflow-login-logs-in-with-valid-credential-9b5d8680"


def _clone(make_origin: Callable[[str], Origin]) -> Path:
    origin = make_origin("with_tests")
    playwright = origin.path / "node_modules" / ".bin" / "playwright"
    playwright.parent.mkdir(parents=True, exist_ok=True)
    playwright.write_text("#!/bin/sh\n")  # untracked: what `npm ci` would install
    return origin.path


def test_the_recorded_list_gives_the_projects_tests_only() -> None:
    (test,) = listed_tests(LISTED, "chromium")  # not setup_/teardown_chromium
    assert test.file == "ui/shopflow/login.spec.ts"
    assert test.title == (
        "ShopFlow login > logs in with valid credentials and lands on the products page"
    )
    assert test.tags == ("@p0", "@smoke", "@mutation-target", "@login-valid-credentials")
    assert test.test_id == LOGIN_TEST
    assert listed_tests(LISTED, "firefox") == []


def _t(file: str, title: str, *tags: str) -> RepoTest:
    return RepoTest(file=file, title=title, tags=tags, test_id=f"t-{abs(hash(title)) % 999}")


TESTS = [
    _t("ui/shop/login.spec.ts", "Login > valid", "@smoke"),
    _t("ui/shop/login.spec.ts", "Login > locked user"),
    _t("ui/cart/cart.spec.ts", "Cart > adds an item", "@smoke"),
]


@pytest.mark.parametrize(
    ("patterns", "titles"),
    [
        ([], ["Login > valid", "Login > locked user", "Cart > adds an item"]),
        (["@smoke"], ["Login > valid", "Cart > adds an item"]),
        (["ui/shop/login.spec.ts"], ["Login > valid", "Login > locked user"]),
        (["tests/ui/cart/cart.spec.ts"], ["Cart > adds an item"]),  # the testDir prefix is ok
        (["ui/cart/"], ["Cart > adds an item"]),
        (["LOCKED"], ["Login > locked user"]),  # title substring, any case
        (["@smoke", "valid"], ["Login > valid", "Cart > adds an item"]),  # no duplicates
    ],
)
def test_select(patterns: list[str], titles: list[str]) -> None:
    assert [t.title for t in select_tests(TESTS, patterns)] == titles


def test_a_pattern_that_finds_nothing_is_an_error() -> None:
    with pytest.raises(SuiteError, match="no repo test matches '@nightly'"):
        select_tests(TESTS, ["@nightly"])
    assert not matches(TESTS[0], "@smok")  # tags match whole


def test_make_copy_links_modules_wraps_fixtures_and_skips_secrets(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    clone = _clone(make_origin)
    folder = workdir / "run"
    approved = make_copy(clone, folder)
    assert (folder / "node_modules").is_symlink()
    assert (folder / "node_modules").resolve() == (clone / "node_modules").resolve()
    assert not (folder / ".env").exists()  # tracked in this origin on purpose: never copied
    wrapped = (folder / "fixtures" / "index.ts").read_text()
    assert wrapped.startswith(WRAPPER_MARK)
    assert "from './index.orig';" in wrapped and "failure-url" in wrapped
    assert (folder / "fixtures" / "index.orig.ts").read_text() == (
        clone / "fixtures" / "index.ts"
    ).read_text()
    assert "fixtures/index.orig.ts" in approved and ".env" not in approved
    assert not any(p.startswith("node_modules") for p in approved)
    verify_manifest(folder, approved)


def test_a_changed_or_added_file_fails_the_manifest(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    folder = workdir / "run"
    approved = make_copy(_clone(make_origin), folder)
    (folder / "pages" / "login.page.ts").write_text("// changed\n")
    with pytest.raises(SuiteError, match="pages/login.page.ts"):
        verify_manifest(folder, approved)
    (folder / "pages" / "login.page.ts").unlink()
    with pytest.raises(SuiteError):
        verify_manifest(folder, approved)
    (folder / "test-results").mkdir()
    (folder / "test-results" / "report.json").write_text("{}")  # results never count
    assert "test-results/report.json" not in manifest(folder)


def test_without_npm_ci_there_is_no_copy(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    with pytest.raises(SuiteError, match="npm ci"):
        make_copy(origin.path, workdir / "run")


def test_copy_run_puts_the_probe_into_every_wrapper(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    folder = workdir / "run"
    make_copy(_clone(make_origin), folder)
    (folder / "test-results").mkdir()
    probe = workdir / "probe"
    copy_run(folder, probe, "      testInfo.annotations.push({ type: 'heal-probe' });\n")
    text = (probe / "fixtures" / "index.ts").read_text()
    assert "page.setDefaultTimeout(5000);" in text
    assert "        testInfo.annotations.push({ type: 'heal-probe' });" in text
    assert not (probe / "test-results").exists() and (probe / "node_modules").is_symlink()
    plain = workdir / "plain"
    copy_run(folder, plain)
    assert (plain / "fixtures" / "index.ts").read_text() == (
        folder / "fixtures" / "index.ts"
    ).read_text()


def _recorded_copy(workdir: Path) -> tuple[Path, RepoSuite]:
    import shutil

    folder = workdir / "copy"
    shutil.copytree(DATA / "files", folder)
    (test,) = listed_tests(LISTED, "chromium")
    suite = RepoSuite(
        repo_url="u", repo_commit="a" * 40, project="chromium", tests=(test,), manifest={}
    )
    return folder, suite


def test_page_files_spec_and_importers(workdir: Path) -> None:
    folder, suite = _recorded_copy(workdir)
    paths = [p for p, _ in page_files(folder)]
    assert paths == ["pages/shopflow/login.page.ts", "pages/shopflow/products.page.ts"]
    (test,) = suite.tests
    assert spec_path(folder, test) == "tests/ui/shopflow/login.spec.ts"
    assert importers(folder, suite, "pages/shopflow/login.page.ts") == (test,)
    assert importers(folder, suite, "pages/shopflow/other.page.ts") == ()
    spec, pages = suite_files(folder, test)
    assert "new LoginPage(page)" in spec
    assert "// pages/shopflow/login.page.ts" in pages and "class ProductsPage" in pages
