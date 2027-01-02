"""The agent's file system. target_app is mounted read-only; notes go to the harness."""

from pathlib import Path

from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import (
    PERMISSION_DENIED,
    DeleteResult,
    EditResult,
    FileUploadResponse,
    WriteResult,
)

from app_knowledge.config import HARNESS_ROOT

READ_ONLY = "read-only: write to /knowledge/ instead"


class ReadOnlyBackend(FilesystemBackend):
    """Every method that could change a file refuses. Async versions call these."""

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=f"{file_path} is {READ_ONLY}")

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:
        return EditResult(error=f"{file_path} is {READ_ONLY}")

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=f"{file_path} is {READ_ONLY}")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error=PERMISSION_DENIED) for path, _ in files]


def make_backend(target: Path, *, root: Path = HARNESS_ROOT) -> CompositeBackend:
    return CompositeBackend(
        # Deep Agents saves large tool results and old messages here by itself: keep it in memory.
        default=StateBackend(),
        routes={
            # Only these two folders. .env, .data and .venv aren't mounted, so they can't be read.
            "/target_app/src/": ReadOnlyBackend(target / "src"),
            "/target_app/tests/": ReadOnlyBackend(target / "tests"),
            "/skills/": ReadOnlyBackend(root / "skills"),
            "/memory/": ReadOnlyBackend(root / "memory"),
            "/knowledge/": FilesystemBackend(root / "knowledge"),
        },
    )
