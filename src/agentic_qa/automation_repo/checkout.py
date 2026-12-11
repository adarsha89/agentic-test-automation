"""Clone the team's automation repo at a pinned commit, and list the files worth reading.

Ported from the AI Knowledge Assistant (app/ingestion/loaders/code.py): allow-listed URL,
`git clone --no-checkout`, fetch the pinned commit when it's missing, detached checkout.
git runs with a fixed argv and no shell. Nothing from the clone is ever executed: no
`npm install`, no scripts, no hooks (a clone doesn't bring hooks with it).
"""

import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path, PurePosixPath

ALLOWED_REPO_PREFIXES = ("https://github.com/adarsha89/",)
_SHA = re.compile(r"^[0-9a-f]{40}$")
_BRANCH = re.compile(r"^agentic-qa/[a-z0-9-]{1,40}-[0-9a-f]{8}$")
# never read, whatever the include globs say: credentials and keys
_SECRET_NAMES = re.compile(r"^(\.env(\..*)?|\.npmrc|id_[a-z0-9]+|credentials(\..*)?)$")
_SECRET_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".crt"})


class CheckoutError(RuntimeError):
    """The repo can't be cloned or checked out as configured."""


def _git(*args: str, cwd: Path | None = None) -> str:
    git = shutil.which("git")
    if git is None:
        raise CheckoutError("git is not installed")
    try:  # argv list (no shell); url and commit are validated before any call
        result = subprocess.run(  # noqa: S603
            [git, *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=300
        )
    except subprocess.CalledProcessError as exc:
        raise CheckoutError(f"git {args[0]} failed: {exc.stderr.strip()[:300]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CheckoutError(f"git {args[0]} timed out") from exc
    return result.stdout


def _has_commit(dest: Path, commit: str) -> bool:
    try:
        _git("cat-file", "-e", f"{commit}^{{commit}}", cwd=dest)
    except CheckoutError:
        return False
    return True


def ensure_checkout(
    url: str,
    commit: str,
    dest: Path,
    *,
    allowed_prefixes: tuple[str, ...] = ALLOWED_REPO_PREFIXES,
) -> Path:
    """Clone once into `dest` (empty or missing), then check out `commit` (detached).
    Idempotent: a later call only fetches when the pinned commit is new."""
    if not url.startswith(allowed_prefixes):
        raise CheckoutError(f"repository not allow-listed: {url}")
    if not _SHA.fullmatch(commit):
        raise CheckoutError(f"not a full commit SHA: {commit!r}")
    if (dest / ".git").exists():
        origin = _git("remote", "get-url", "origin", cwd=dest).strip()
        if origin != url:
            raise CheckoutError(
                f"{dest} is a clone of {origin}, not {url}: empty the folder to switch repos"
            )
        if changed := changed_paths(dest):  # never index or overwrite work under review
            raise CheckoutError(
                f"{dest} has uncommitted changes ({', '.join(changed[:5])}"
                f"{', ...' if len(changed) > 5 else ''}), from an earlier run? Commit and push "
                "them, then set APP_AUTOMATION_REPO_COMMIT to the new SHA; or discard them"
            )
    else:
        if dest.exists() and any(dest.iterdir()):
            raise CheckoutError(f"{dest} is not empty and not a git clone: empty it first")
        dest.mkdir(parents=True, exist_ok=True)
        _git("clone", "--quiet", "--no-checkout", "--", url, str(dest))
    if not _has_commit(dest, commit):
        _git("fetch", "--quiet", "origin", commit, cwd=dest)
    _git("checkout", "--quiet", "--detach", commit, cwd=dest)
    return dest


def changed_paths(root: Path) -> list[str]:
    """Modified, staged or untracked paths (git-ignored ones such as node_modules excluded)."""
    lines = _git("status", "--porcelain", "--untracked-files=all", cwd=root).splitlines()
    return [line[3:] for line in lines if line.strip()]


def head(root: Path) -> str:
    return _git("rev-parse", "HEAD", cwd=root).strip()


def tracked_files(root: Path) -> set[str]:
    return set(_git("ls-files", cwd=root).splitlines())


def create_branch(root: Path, branch: str) -> None:
    """A new local branch at HEAD, checked out. Nothing is committed or pushed."""
    if not _BRANCH.fullmatch(branch):
        raise CheckoutError(f"unsafe branch name: {branch!r}")
    _git("checkout", "--quiet", "-b", branch, cwd=root)


def commit_date(root: Path, commit: str) -> datetime:
    return datetime.fromisoformat(_git("show", "-s", "--format=%cI", commit, cwd=root).strip())


def is_secret_file(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return bool(_SECRET_NAMES.match(name)) or PurePosixPath(name).suffix in _SECRET_SUFFIXES


def globs(text: str) -> tuple[str, ...]:
    return tuple(g.strip() for g in text.split(",") if g.strip())


def list_files(root: Path, include: tuple[str, ...], exclude: tuple[str, ...]) -> list[str]:
    """Tracked files only (`git ls-files`): never node_modules or untracked local files.
    Symlinks are skipped: one could point outside the clone."""
    files: list[str] = []
    for path in _git("ls-files", cwd=root).splitlines():
        pure = PurePosixPath(path)
        if not any(pure.full_match(p) for p in include):
            continue
        if any(pure.full_match(p) for p in exclude) or is_secret_file(path):
            continue
        full = root / path
        if full.is_symlink() or not full.is_file():
            continue
        if not full.resolve().is_relative_to(root.resolve()):
            continue
        files.append(path)
    return sorted(files)
