"""Clone at a pinned commit, list only the files worth reading. Local repos, no network."""

from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_qa.automation_repo.checkout import (
    CheckoutError,
    ensure_checkout,
    globs,
    is_secret_file,
    list_files,
)
from agentic_qa.config import Settings
from tests.automation_repo.conftest import Origin, git


def _clone(origin: Origin, dest: Path, commit: str | None = None) -> Path:
    return ensure_checkout(
        origin.url, commit or origin.commit, dest, allowed_prefixes=(origin.url,)
    )


def test_clones_and_checks_out_the_pinned_commit(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    first = origin.commit
    second = origin.commit_change("README.md", "# changed\n")

    root = _clone(origin, workdir / "clone", first)
    assert git(root, "rev-parse", "HEAD") == first  # pinned, not the newest commit
    assert "# Framework" in (root / "README.md").read_text()

    _clone(origin, root, second)  # idempotent: the same folder moves to the new pin
    assert git(root, "rev-parse", "HEAD") == second
    assert (root / "README.md").read_text() == "# changed\n"


def test_an_existing_empty_folder_is_cloned_into(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    (workdir / "clone").mkdir()  # like the project's empty automation_repo/
    root = _clone(make_origin("framework_only"), workdir / "clone")
    assert (root / "pages" / "base.page.ts").is_file()


def test_a_url_outside_the_allow_list_is_refused(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("framework_only")
    with pytest.raises(CheckoutError, match="not allow-listed"):
        ensure_checkout(origin.url, origin.commit, workdir / "clone")  # default allow-list
    assert not (workdir / "clone").exists()


@pytest.mark.parametrize("commit", ["main", "abc123", "HEAD"])
def test_only_a_full_sha_is_accepted(
    make_origin: Callable[[str], Origin], workdir: Path, commit: str
) -> None:
    origin = make_origin("framework_only")
    with pytest.raises(CheckoutError, match="full commit SHA"):
        _clone(origin, workdir / "clone", commit)


def test_a_folder_with_other_content_is_never_overwritten(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    dest = workdir / "clone"
    dest.mkdir()
    (dest / "notes.txt").write_text("mine")
    with pytest.raises(CheckoutError, match="not empty and not a git clone"):
        _clone(make_origin("framework_only"), dest)
    assert (dest / "notes.txt").read_text() == "mine"


def test_a_clone_of_another_repo_is_refused(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    dest = _clone(make_origin("framework_only"), workdir / "clone")
    other = make_origin("with_tests")
    with pytest.raises(CheckoutError, match="is a clone of"):
        _clone(other, dest)


def test_only_tracked_included_non_secret_files_are_listed(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    root = _clone(make_origin("with_tests"), workdir / "clone")
    (root / "pages" / "untracked.page.ts").write_text("export class X {}\n")
    (root / "pages" / "link.ts").symlink_to("/etc/hosts")  # untracked anyway, never followed
    s = Settings()
    files = list_files(root, globs(s.automation_repo_include), globs(s.automation_repo_exclude))
    assert files == [
        "README.md",
        "data/users.json",
        "fixtures/index.ts",
        "package.json",
        "pages/base.page.ts",
        "pages/login.page.ts",
        "playwright.config.ts",
        "tests/login.spec.ts",
        "tsconfig.json",
        "utils/url.ts",
    ]  # no .env, no node_modules, nothing untracked


def test_a_tracked_symlink_is_skipped(make_origin: Callable[[str], Origin], workdir: Path) -> None:
    origin = make_origin("with_tests")
    (origin.path / "pages" / "escape.page.ts").symlink_to("/etc/hosts")
    git(origin.path, "add", "-A")
    git(origin.path, "commit", "-q", "-m", "link")
    root = _clone(origin, workdir / "clone", git(origin.path, "rev-parse", "HEAD"))
    assert "pages/escape.page.ts" not in list_files(root, ("pages/**",), ())


@pytest.mark.parametrize(
    ("path", "secret"),
    [
        (".env", True),
        ("config/.env.staging", True),
        ("certs/server.pem", True),
        (".npmrc", True),
        ("credentials.json", True),
        ("config/env.ts", False),
        ("pages/login.page.ts", False),
    ],
)
def test_secret_files(path: str, secret: bool) -> None:
    assert is_secret_file(path) is secret


def test_uncommitted_changes_in_the_clone_are_never_overwritten(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    root = _clone(origin, workdir / "clone")
    (root / "tests" / "login.spec.ts").write_text("// under review\n", encoding="utf-8")
    (root / "tests" / "new.spec.ts").write_text("// new\n", encoding="utf-8")

    with pytest.raises(
        CheckoutError, match=r"has uncommitted changes \(tests/login\.spec\.ts, tests/new\.spec"
    ):
        _clone(origin, root, origin.commit_change("README.md", "# moved on\n"))

    assert (root / "tests" / "login.spec.ts").read_text() == "// under review\n"
    assert git(root, "rev-parse", "HEAD") == origin.commit  # not moved to the new pin
