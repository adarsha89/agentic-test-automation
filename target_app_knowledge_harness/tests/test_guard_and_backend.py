from pathlib import Path

import pytest

from app_knowledge.backend import make_backend
from app_knowledge.guard import TargetAppModified, target_unchanged

CODE = "/target_app/src/shop/routes.py"


def test_guard_reports_a_new_file(root: Path) -> None:
    with pytest.raises(TargetAppModified, match="new.py"), target_unchanged(root / "target_app"):
        (root / "target_app/src/new.py").write_text("")


async def test_every_write_method_is_refused(root: Path) -> None:
    backend = make_backend(root / "target_app", root=root)
    with target_unchanged(root / "target_app"):
        results = [
            backend.write("/target_app/src/new.py", "x"),
            backend.edit(CODE, "router", "x"),
            backend.delete(CODE),
            *backend.upload_files([(CODE, b"x")]),
            await backend.awrite("/target_app/src/new.py", "x"),
            await backend.aedit(CODE, "router", "x"),
            await backend.adelete(CODE),
            *await backend.aupload_files([(CODE, b"x")]),
        ]
    assert all(result.error for result in results)


def test_code_is_readable_and_a_link_to_a_secret_is_not(root: Path) -> None:
    backend = make_backend(root / "target_app", root=root)
    assert backend.read(CODE).error is None
    (root / "target_app/src/link.py").symlink_to(root / "target_app/.env")
    with pytest.raises(ValueError, match="outside"):
        backend.read("/target_app/src/link.py")


def test_notes_are_written_to_the_harness(root: Path) -> None:
    assert make_backend(root / "target_app", root=root).write("/knowledge/a.md", "hi").error is None
    assert (root / "knowledge/a.md").read_text() == "hi"
