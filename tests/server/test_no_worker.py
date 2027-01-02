"""The website without a worker: what only a worker can do is refused, never left waiting."""

import pytest

from agentic_qa_server.settings import ServerSettings
from tests.server.conftest import Client


@pytest.fixture
def settings(settings: ServerSettings) -> ServerSettings:
    return settings.model_copy(update={"worker_available": False})


async def test_work_for_the_worker_is_refused(ann: Client) -> None:
    assert (await ann.ok("GET", "/me"))["runs_available"] is False
    for path, body in (
        ("/runs", {"mode": "create", "story": "As a user I log in", "dry_run": True}),
        ("/checks/target", None),
        ("/uploads", {"purpose": "knowledge", "name": "a.md"}),
    ):
        refused = await ann.call("POST", ann.at + path, json=body)
        assert refused.status_code == 409, (path, refused.text)
        assert "switched off" in refused.json()["detail"]
    assert await ann.ok("GET", f"{ann.at}/runs") == []
    await ann.ok("GET", ann.at)  # settings still open
