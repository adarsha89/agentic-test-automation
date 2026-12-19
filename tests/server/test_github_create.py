"""Create the test repository: from the button to the connected repository."""

from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from agentic_qa_server.connections.github import GitHub, GitHubError, NotInstalled
from agentic_qa_server.schemas import Repository
from agentic_qa_server.settings import ServerSettings
from tests.server.conftest import Client, member

MADE = Repository(full_name="acme/qa", installation_id=7, from_sample=True)


@pytest.fixture
def settings(settings: ServerSettings) -> ServerSettings:
    given = {"github_app_id": "1", "github_private_key": "k", "github_app_slug": "app"}
    return ServerSettings.model_validate({**settings.model_dump(), **given})


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """What GitHub does, one per callback."""
    found: list[Any] = []

    def create(_: GitHub, code: str, wanted: str) -> Repository:
        assert (code, wanted) == ("c", "acme/qa")
        answer = found.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Repository.model_validate(answer)

    monkeypatch.setattr(GitHub, "create_from_sample", create)
    yield found
    assert not found


async def start(who: Client) -> str:
    body = {"full_name": "acme/qa"}
    url = urlsplit((await who.ok("POST", f"{who.at}/github/repository", json=body))["url"])
    assert (url.netloc, url.path) == ("github.com", "/login/oauth/authorize")
    state: str = parse_qs(url.query)["state"][0]
    return state


async def back(who: Client, state: str, code: str = "c") -> Any:
    return await who.http.get("/api/github/callback", params={"state": state, "code": code})


async def test_a_repository_is_created_connected_and_tested(
    ann: Client, answers: list[Any]
) -> None:
    answers.append(MADE)
    answer = await back(ann, await start(ann))
    assert answer.status_code == 307
    assert answer.headers["location"].endswith(f"/orgs/{ann.org}/settings")
    w = await ann.ok("GET", ann.at)
    assert w["config"]["repository"]["full_name"] == "acme/qa"
    assert w["config"]["repository"]["installation_id"] == 7
    assert w["checks"]["repository"]["status"] == "testing"


async def test_a_link_sent_to_somebody_else_does_nothing(ann: Client, answers: list[Any]) -> None:
    state = await start(ann)
    ann.http.cookies.clear()  # the other person's browser
    assert (await back(ann, state)).status_code == 400
    await start(ann)  # a browser with a cookie of its own
    assert (await back(ann, state)).status_code == 400
    assert (await ann.ok("GET", ann.at))["config"]["repository"] is None


async def test_without_the_app_github_asks_to_install_it_once(
    ann: Client, answers: list[Any]
) -> None:
    answers += [NotInstalled("no"), NotInstalled("install it first")]
    url = urlsplit((await back(ann, await start(ann))).headers["location"])
    assert url.path == "/apps/app/installations/new"
    answer = await back(ann, parse_qs(url.query)["state"][0])
    assert answer.headers["location"].endswith("/settings")  # no endless loop
    check = (await ann.ok("GET", ann.at))["checks"]["repository"]
    assert check["status"] == "failed" and "install it first" in check["message"]


async def test_a_problem_is_shown_in_settings(ann: Client, answers: list[Any]) -> None:
    answers.append(GitHubError("the name is taken"))
    assert (await back(ann, await start(ann))).status_code == 307
    w = await ann.ok("GET", ann.at)
    assert w["checks"]["repository"]["message"] == "the name is taken"
    assert w["config"]["repository"] is None
    await back(ann, await start(ann), code="")  # pressed Cancel on GitHub
    message = (await ann.ok("GET", ann.at))["checks"]["repository"]["message"]
    assert "did not get your agreement" in message


async def test_only_an_admin_creates_and_only_with_a_possible_name(ann: Client) -> None:
    path = f"{ann.at}/github/repository"
    tester = await member(ann, "tester")
    assert (await tester.call("POST", path, json={"full_name": "acme/qa"})).status_code == 403
    for bad in ("", "qa", "/qa", "acme/", "a/b c", "a/b/c", "../x/y"):
        assert (await ann.call("POST", path, json={"full_name": bad})).status_code == 422
