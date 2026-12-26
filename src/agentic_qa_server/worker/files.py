"""A run's work folder between workers: kept in S3 while nobody works on the run (H3)."""

import asyncio
import io
import shutil
import tarfile
import uuid
from pathlib import Path

from agentic_qa.engine.config import SANDBOX_ROOT
from agentic_qa_server.aws import Aws, prefix
from agentic_qa_server.worker.config import EXPLORE_MEMORY, work_root

MAX_BYTES = 500_000_000
MAX_MEMORY_BYTES = 5_000_000
SKIP = {"node_modules", "mcp-output"}


def _pack(root: Path) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for path in sorted(root.rglob("*")):
            inside = path.relative_to(root)
            if path.is_file() and not path.is_symlink() and not SKIP & set(inside.parts):
                tar.add(path, arcname=inside.as_posix(), recursive=False)
    return out.getvalue()


def _unpack(data: bytes, root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(root, filter="data")


def _read_inside(folder: Path, name: str) -> bytes | None:
    """The names come from a runner's report: nothing outside the run's folder is published."""
    path = (folder / name).resolve()
    return path.read_bytes() if path.is_relative_to(folder.resolve()) and path.is_file() else None


class WorkFolder:
    def __init__(self, aws: Aws, org: uuid.UUID, workspace: uuid.UUID, run_id: uuid.UUID) -> None:
        self.aws = aws
        self.root = work_root(run_id)
        self._runs = f"{prefix(org, workspace)}runs/"
        self._key = f"{self._runs}{run_id}/work.tar.gz"
        self._results = f"{self._runs}{run_id}/results/"
        # one per workspace, deleted with it: no customer's facts reach another workspace
        self._memory_key = f"{prefix(org, workspace)}memory/{EXPLORE_MEMORY}"
        self._memory: bytes | None = None  # as it was before this run

    async def save(self) -> None:
        if self.root.is_dir():
            data = await asyncio.to_thread(_pack, self.root)
            await self.aws.put(self._key, data, "application/gzip")

    async def restore(self) -> None:
        """Always from S3: another worker may have gone on since this one last had the run."""
        if await self.aws.size(self._key) is not None:
            data = await self.aws.get(self._key, MAX_BYTES)
            await asyncio.to_thread(_unpack, data, self.root)

    async def restore_memory(self) -> None:
        """What earlier runs of the workspace learnt about its app. The newest, not the one in
        the run's own work folder. Two runs at once: the last to finish wins."""
        size = await self.aws.size(self._memory_key)
        if size is None or size > MAX_MEMORY_BYTES:
            return
        self._memory = await self.aws.get(self._memory_key, MAX_MEMORY_BYTES)
        self.root.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread((self.root / EXPLORE_MEMORY).write_bytes, self._memory)

    async def save_memory(self) -> None:
        data = await asyncio.to_thread(_read_inside, self.root, EXPLORE_MEMORY)
        if data is not None and data != self._memory:
            await self.aws.put(self._memory_key, data, "application/json")

    async def copy_tests_of(self, source: uuid.UUID) -> None:
        """Run tests again: the earlier run's test folder and page snapshots, as a copy."""
        key = f"{self._runs}{source}/work.tar.gz"
        data = await self.aws.get(key, MAX_BYTES)
        place = SANDBOX_ROOT / "work" / f"source-{self.root.name}"

        def copy() -> None:
            _unpack(data, place)
            for name in ("generated_tests", "snapshots"):
                if (place / name).is_dir():
                    shutil.copytree(place / name, self.root / name, dirs_exist_ok=True)
            shutil.rmtree(place, ignore_errors=True)

        await asyncio.to_thread(copy)

    def remove(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    async def publish(self, folder: Path, files: list[tuple[str, str]]) -> list[dict[str, str]]:
        """(label, path inside folder) -> what the run page links to."""
        types = {".html": "text/html", ".png": "image/png", ".zip": "application/zip"}
        out = []
        for label, name in files:
            path = folder / name
            data = await asyncio.to_thread(_read_inside, folder, name)
            if data is None:
                continue
            kind = types.get(path.suffix, "text/plain; charset=utf-8")
            await self.aws.put(self._results + name, data, kind)
            out.append({"label": label, "path": name})
        return out
