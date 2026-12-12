"""Write the approved repo changes into the clone's working tree. Code only, no model.

    build_changes(...)  -> RepoChanges        # hashes + unified diff, for the gate
    apply_changes(...)  -> RepoWriteResult    # after approval: re-check, branch, write

Nothing is committed here: --commit does that after its own approval (D93), otherwise the
person reviews `git -C automation_repo diff` and commits. Nothing is ever pushed.

Before writing, every check that held when the diff was drawn is made again (HEAD is
the pinned commit, the tree is clean, each extended file is byte for byte the one diffed, no
created file exists, each approved content still has its hash), so what lands on disk is
exactly what was approved.
"""

import difflib
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

from agentic_qa.automation_repo.checkout import CheckoutError, changed_paths, create_branch, head
from agentic_qa.state import RepoChanges, RepoFileChange, RepoWriteAction, RepoWriteResult

_SLUG = re.compile(r"[^a-z0-9-]+")


class ApplyError(RuntimeError):
    """The clone changed since the diff was approved, or a path is unsafe: nothing written."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def branch_name(story_id: str, run_id: str) -> str:
    slug = _SLUG.sub("-", story_id.lower()).strip("-")[:40] or "story"
    return f"agentic-qa/{slug}-{run_id[:8]}"


def inside(root: Path, path: str) -> Path:
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ApplyError(f"{path} is outside the automation repo")
    return target


def read_current(root: Path, path: str) -> str | None:
    target = inside(root, path)
    if target.is_symlink():
        raise ApplyError(f"{path} is a symlink")
    return target.read_text(encoding="utf-8") if target.is_file() else None


def _diff(path: str, old: str | None, new: str) -> tuple[str, int, int]:
    lines = list(
        difflib.unified_diff(
            (old or "").splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile="/dev/null" if old is None else f"a/{path}",
            tofile=f"b/{path}",
        )
    )
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    return text, added, removed


def build_changes(
    root: Path,
    *,
    commit: str,
    branch: str,
    contents: Mapping[str, str],
    actions: Mapping[str, RepoWriteAction],
    notes: str = "",
) -> RepoChanges:
    """contents: path -> the complete new file (already checked by the node)."""
    files: list[RepoFileChange] = []
    diffs: list[str] = []
    for path in sorted(contents):
        old = read_current(root, path)
        new = contents[path]
        text, added, removed = _diff(path, old, new)
        diffs.append(text)
        files.append(
            RepoFileChange(
                path=path,
                action=actions[path],
                content=new,
                sha256=sha256(new),
                base_sha256=None if old is None else sha256(old),
                added=added,
                removed=removed,
            )
        )
    return RepoChanges(
        repo_commit=commit, branch=branch, files=tuple(files), diff="".join(diffs), notes=notes
    )


def apply_changes(root: Path, changes: RepoChanges) -> RepoWriteResult:
    try:
        if (at := head(root)) != changes.repo_commit:
            raise ApplyError(
                f"the clone is at {at[:12]}, not the analysed {changes.repo_commit[:12]}"
            )
        if changed := changed_paths(root):
            raise ApplyError(f"the clone has uncommitted changes: {', '.join(changed[:5])}")
    except CheckoutError as exc:
        raise ApplyError(str(exc)) from exc
    for f in changes.files:  # all checks first: either every file is written or none
        if sha256(f.content) != f.sha256:
            raise ApplyError(f"{f.path} changed after approval")
        current = read_current(root, f.path)
        if f.action == "create" and current is not None:
            raise ApplyError(f"{f.path} exists now; it was to be created")
        if f.action == "extend" and (current is None or sha256(current) != f.base_sha256):
            raise ApplyError(f"{f.path} is not the file the diff was drawn from")
    try:
        create_branch(root, changes.branch)
    except CheckoutError as exc:
        raise ApplyError(str(exc)) from exc
    for f in changes.files:
        target = inside(root, f.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f.content, encoding="utf-8")
    return RepoWriteResult(branch=changes.branch, files=tuple(f.path for f in changes.files))
