"""Write approved repo changes: re-check everything, new local branch, no commit."""

from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_qa.automation_repo.apply import (
    ApplyError,
    apply_changes,
    branch_name,
    build_changes,
    sha256,
)
from agentic_qa.automation_repo.checkout import ensure_checkout
from agentic_qa.state import RepoChanges
from tests.automation_repo.conftest import Origin, git

BRANCH = "agentic-qa/kan-1-0123abcd"
NEW_SPEC = "import { test } from '../fixtures';\n\ntest('x', async () => {});\n"


def _clone(origin: Origin, dest: Path, commit: str | None = None) -> Path:
    return ensure_checkout(
        origin.url, commit or origin.commit, dest, allowed_prefixes=(origin.url,)
    )


def _changes(root: Path, commit: str) -> RepoChanges:
    readme = (root / "README.md").read_text(encoding="utf-8")
    return build_changes(
        root,
        commit=commit,
        branch=BRANCH,
        contents={"README.md": readme + "\nOne more line.\n", "tests/new.spec.ts": NEW_SPEC},
        actions={"README.md": "extend", "tests/new.spec.ts": "create"},
        notes="two files",
    )


def _status(root: Path) -> list[str]:
    return [line.strip() for line in git(root, "status", "--porcelain").splitlines()]


def test_branch_names_are_safe_and_per_run() -> None:
    assert branch_name("KAN-1", "0123abcd" * 4) == BRANCH
    assert branch_name("Shop 17/../x", "f" * 32) == "agentic-qa/shop-17-x-ffffffff"


def test_changes_carry_hashes_and_a_unified_diff(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    root = _clone(origin, workdir / "clone")
    old = (root / "README.md").read_text(encoding="utf-8")

    changes = _changes(root, origin.commit)

    readme, spec = changes.files
    assert (readme.action, readme.base_sha256, readme.added, readme.removed) == (
        "extend", sha256(old), 2, 0,
    )  # fmt: skip
    assert (spec.action, spec.base_sha256, spec.added) == ("create", None, 3)
    assert spec.sha256 == sha256(NEW_SPEC)
    assert "--- a/README.md\n+++ b/README.md\n" in changes.diff
    assert "--- /dev/null\n+++ b/tests/new.spec.ts\n@@ -0,0 +1,3 @@\n+import { test }" in (
        changes.diff
    )
    assert _status(root) == []  # building the diff writes nothing


def test_apply_writes_on_a_new_local_branch_and_commits_nothing(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    root = _clone(origin, workdir / "clone")

    result = apply_changes(root, _changes(root, origin.commit))

    assert result.branch == BRANCH
    assert result.files == ("README.md", "tests/new.spec.ts")
    assert git(root, "branch", "--show-current") == BRANCH
    assert git(root, "rev-parse", "HEAD") == origin.commit
    assert _status(root) == ["M README.md", "?? tests/new.spec.ts"]
    assert (root / "tests" / "new.spec.ts").read_text() == NEW_SPEC


def test_a_clone_moved_to_another_commit_is_refused(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    root = _clone(origin, workdir / "clone")
    changes = _changes(root, origin.commit)
    _clone(origin, root, origin.commit_change("README.md", "# moved on\n"))

    with pytest.raises(ApplyError, match="the clone is at .*, not the analysed"):
        apply_changes(root, changes)
    assert not (root / "tests" / "new.spec.ts").exists()


def test_local_edits_since_the_diff_are_refused(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    root = _clone(origin, workdir / "clone")
    changes = _changes(root, origin.commit)
    (root / "README.md").write_text("# edited by hand\n", encoding="utf-8")

    with pytest.raises(ApplyError, match="uncommitted changes: README.md"):
        apply_changes(root, changes)
    assert (root / "README.md").read_text() == "# edited by hand\n"
    assert git(root, "branch", "--show-current") == ""  # still detached: no branch made


def test_content_changed_after_approval_is_refused(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    root = _clone(origin, workdir / "clone")
    changes = _changes(root, origin.commit)
    spec = changes.files[1].model_copy(update={"content": NEW_SPEC + "// injected\n"})
    tampered = changes.model_copy(update={"files": (changes.files[0], spec)})

    with pytest.raises(ApplyError, match="tests/new.spec.ts changed after approval"):
        apply_changes(root, tampered)
    assert _status(root) == []  # all checks run before any file is written
