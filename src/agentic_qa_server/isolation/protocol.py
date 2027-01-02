"""What travels between the worker, the launcher and a runner container: a tar each way."""

import io
import json
import tarfile
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal

Kind = Literal["run", "run_repo", "gate", "gate_repo", "list_repo_tests", "browser"]
MAX_IN = 100 * 1024 * 1024
MAX_OUT = 200 * 1024 * 1024
MAX_FILES = 5_000
JOB, RESULT, FILES = "job.json", "result.json", "files"

# The engine settings a job needs. Nothing else is sent: no model key, no Jira or GitHub token.
JOB_SETTINGS = frozenset(
    {
        "target_base_url",
        "target_app_description",
        "target_app_name",
        "target_throwaway",
        "target_start_path",
        "target_allowed_origins",
        "repo_test_env",
        "capture_snapshots",
        "repo_project",
        "gate_timeout_s",
        "execution_timeout_s",
        "target_bugs",
        "target_ui_variant",
    }
)


class ProtocolError(RuntimeError):
    """A tar that doesn't hold what it must, or too much."""


def pack(
    document: str, data: Mapping[str, Any], folder: Path | None, skip: Iterable[str] = ()
) -> bytes:
    """One JSON document and the regular files of `folder` (no links, no node_modules)."""
    ignored = {"node_modules", ".git", *skip}
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        body = json.dumps(data).encode()
        info = tarfile.TarInfo(document)
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
        if folder is not None:
            for path in sorted(folder.rglob("*")):
                inside = path.relative_to(folder)
                if path.is_symlink() or not path.is_file() or ignored & set(inside.parts):
                    continue
                tar.add(path, arcname=f"{FILES}/{inside.as_posix()}", recursive=False)
    return out.getvalue()


def unpack(
    data: bytes, document: str, folder: Path, *, only: Iterable[str] | None = None, limit: int
) -> dict[str, Any]:
    """The JSON document; the files are written below `folder`. Everything in the tar is
    untrusted: only plain files with harmless names, never through a link, within `limit`.
    only: top-level folders that may be written; the rest is dropped (a runner may return
    results, never a changed test)."""
    allowed = None if only is None else set(only)
    found: dict[str, Any] | None = None
    total = count = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                total, count = total + member.size, count + 1
                if total > limit or count > MAX_FILES:
                    raise ProtocolError("the files of this job are larger than allowed")
                source = tar.extractfile(member)
                if source is None:
                    continue
                if member.name == document:
                    found = json.load(source)
                    continue
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or path.parts[0] != FILES:
                    raise ProtocolError("unexpected file name")
                inside = path.parts[1:]
                if not inside or (allowed is not None and inside[0] not in allowed):
                    continue
                target = folder.joinpath(*inside)
                if not target.parent.resolve().is_relative_to(folder.resolve()):
                    raise ProtocolError("unexpected file name")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.unlink(missing_ok=True)  # never write through an existing link
                target.write_bytes(source.read())
    except (tarfile.TarError, ValueError, EOFError, OSError) as exc:
        raise ProtocolError(f"not a valid job archive: {type(exc).__name__}") from exc
    if not isinstance(found, dict):
        raise ProtocolError(f"no {document}")
    return found
