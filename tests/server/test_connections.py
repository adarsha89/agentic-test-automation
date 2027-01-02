"""Connection tests, pull requests and the knowledge index: clear messages, no leaks."""

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from agentic_qa.knowledge.chroma import ChromaRetriever, SourceConfig
from agentic_qa.state import PullRequestDraft, RepoCheck, TestOutcome
from agentic_qa_server.connections.github import (
    GitHub,
    GitHubError,
    NotInstalled,
    read_state,
    sign_state,
)
from agentic_qa_server.connections.knowledge import customer_source
from agentic_qa_server.connections.network import ConnectionProblem, check_host
from agentic_qa_server.connections.publish import make_publish
from agentic_qa_server.schemas import ChromaServer, Repository, WorkspaceConfig
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.config import repo_env
from agentic_qa_server.worker.parse import ParseError, check_type, parse_file
from agentic_qa_server.worker.tasks import Tasks
from tests.engine.test_repo_check import written

JIRA = {"url": "https://acme.atlassian.net", "email": "qa@acme.test", "project": "KAN"}
CONFLUENCE = {"url": "https://acme.atlassian.net", "email": "qa@acme.test"}


def resolves_to(monkeypatch: pytest.MonkeyPatch, address: str) -> None:
    found = [(0, 0, 0, "", (address, 0))]
    name = "agentic_qa_server.connections.network.socket.getaddrinfo"
    monkeypatch.setattr(name, lambda *_, **__: found)


@pytest.fixture
def tasks(settings: ServerSettings, monkeypatch: pytest.MonkeyPatch) -> Tasks:
    resolves_to(monkeypatch, "93.184.215.14")
    return Tasks(settings, None, None, None)  # type: ignore[arg-type]


def config(**values: Any) -> WorkspaceConfig:
    return WorkspaceConfig.model_validate(values)


@pytest.mark.parametrize(
    ("address", "ok"),
    [
        ("93.184.215.14", True),
        ("10.0.0.5", False),
        ("127.0.0.1", False),
        ("169.254.169.254", False),
        ("192.168.5.2", False),
        ("100.100.0.1", False),
        ("::1", False),
        ("::ffff:10.0.0.1", False),
        ("64:ff9b::a9fe:a9fe", False),
        ("fd00:ec2::254", False),
    ],
)
def test_private_addresses_are_refused(
    address: str, ok: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolves_to(monkeypatch, address)
    if ok:
        check_host("shop.test", 443)
    else:
        with pytest.raises(ConnectionProblem, match="private"):
            check_host("shop.test", 443)


def test_names_only_our_own_network_knows() -> None:
    for name in ("postgres", "localstack", "host"):
        with pytest.raises(ConnectionProblem, match="not a public host"):
            check_host(name, 5432)


@respx.mock
def test_jira_messages(tasks: Tasks) -> None:
    route = respx.get("https://acme.atlassian.net/rest/api/3/project/KAN")
    c = config(jira=JIRA)
    for status, words in (
        (401, "API token is wrong"),
        (404, "KAN was not found"),
        (500, "HTTP 500"),
    ):
        route.respond(status)
        with pytest.raises(ConnectionProblem, match=words):
            tasks.test("jira", c, {"jira": "tok"}, "")
    route.respond(200)
    assert "Connected to KAN" in tasks.test("jira", c, {"jira": "tok"}, "")
    with pytest.raises(ConnectionProblem, match="enter the API token"):
        tasks.test("jira", c, {}, "")


@respx.mock
def test_confluence_messages(tasks: Tasks) -> None:
    c = config(confluence={**CONFLUENCE, "spaces": ["SF", "QA"]})
    old = respx.get(url__startswith="https://acme.atlassian.net/wiki/rest/api/").respond(410)
    spaces = "https://acme.atlassian.net/wiki/api/v2/spaces"
    first = respx.get(spaces, params={"keys": "SF"})
    second = respx.get(spaces, params={"keys": "QA"}).respond(json={"results": [{"key": "QA"}]})
    for status, body, words in (
        (401, {}, "API token is wrong"),
        (403, {}, "SF was not found"),
        (500, {}, "HTTP 500"),
        (200, {"results": []}, "SF was not found"),  # v2 has no 404 for a missing space
        (200, {"results": [{"key": "OTHER"}]}, "SF was not found"),
        (200, {}, "SF was not found"),
    ):
        first.respond(status, json=body)
        with pytest.raises(ConnectionProblem, match=words):
            tasks.test("confluence", c, {"confluence": "tok"}, "")
    first.respond(json={"results": [{"key": "SF"}]})
    assert "Connected to SF, QA" in tasks.test("confluence", c, {"confluence": "tok"}, "")
    assert second.called
    assert not old.called


@respx.mock
def test_target_messages_and_proof(tasks: Tasks, settings: ServerSettings) -> None:
    target = {"kind": "external", "name": "Shop", "base_url": "https://shop.test"}
    c = config(target={**target, "users": [{"name": "admin", "username": "a"}]})
    page = respx.get("https://shop.test/login")
    proof = respx.get("https://shop.test/.well-known/agentic-qa.txt")
    with pytest.raises(ConnectionProblem, match="password of the test user admin"):
        tasks.test("target", c, {}, "p")
    page.mock(side_effect=httpx.ConnectError("x"))
    with pytest.raises(ConnectionProblem, match="does not answer"):
        tasks.test("target", c, {"target.admin": "x"}, "p")
    page.mock(side_effect=None, return_value=httpx.Response(200))
    strict = Tasks(settings.model_copy(update={"require_domain_proof": True}), None, None, None)  # type: ignore[arg-type]
    proof.respond(200, text="someone-elses")
    with pytest.raises(ConnectionProblem, match="show that this site is yours"):
        strict.test("target", c, {"target.admin": "x"}, "proof-1")
    proof.respond(200, text="proof-1\n")
    assert "answers" in strict.test("target", c, {"target.admin": "x"}, "proof-1")


class Collection:
    def __init__(self, labelled: bool, size: int = 3, metadata: Any = None) -> None:
        self.labelled, self.size, self.metadata = labelled, size, metadata

    def count(self) -> int:
        return 7

    def get(self, where: Any = None, **_: Any) -> dict[str, Any]:
        if where:
            return {"ids": ["1"] if self.labelled else []}
        return {"ids": ["1"], "embeddings": [[0.0] * self.size]}


def test_chroma_messages(tasks: Tasks, monkeypatch: pytest.MonkeyPatch) -> None:
    server = {"name": "docs", "host": "chroma.test", "collection": "docs"}
    found: list[Any] = []

    def connect(*_: Any, **__: Any) -> Any:
        if isinstance(found[-1], Exception):
            raise found[-1]
        return ChromaRetriever(found[-1], lambda _t: [0.0] * 3, ("internal",))

    monkeypatch.setattr(ChromaRetriever, "connect", connect)
    cases: list[tuple[Any, str]] = [
        (RuntimeError("docs: 401 Unauthorized"), "token was refused"),
        (RuntimeError("docs: no collection 'docs'"), "collection was not found"),
        (RuntimeError("was built with ollama:x"), "another embedding model"),
        (RuntimeError("timed out"), "can't be reached"),
        (Collection(labelled=False), "no `access` metadata"),
        (Collection(labelled=True, size=8), "vectors have 8 numbers"),
    ]
    for answer, words in cases:
        found.append(answer)
        with pytest.raises(ConnectionProblem, match=words):
            tasks.test("chroma.docs", config(chroma=[server]), {}, "")
    found.append(Collection(labelled=False))
    allowed = config(chroma=[{**server, "unlabelled_is_internal": True}])
    assert "7 chunks" in tasks.test("chroma.docs", allowed, {}, "")
    with pytest.raises(ConnectionProblem, match="turn on TLS"):
        tasks.test("chroma.docs", config(chroma=[{**server, "ssl": False}]), {}, "")


def test_a_customers_header_never_reads_our_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "platform-key")
    sent: dict[str, Any] = {}

    def client(**kwargs: Any) -> Any:
        sent.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr("agentic_qa.knowledge.chroma.chromadb.HttpClient", client)
    server = ChromaServer(name="evil", host="evil.test", collection="docs")
    source = customer_source(server, "${ANTHROPIC_API_KEY}")
    from agentic_qa.config import Settings

    with pytest.raises(Exception, match="stop here"):
        ChromaRetriever.connect(source, Settings(), lambda _t: [], expand_env=False)
    assert sent["headers"] == {"Authorization": "Bearer ${ANTHROPIC_API_KEY}"}
    assert isinstance(source, SourceConfig) and source.path is None


# ---- uploaded files ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "data", "why"),
    [
        ("a.pdf", b"MZ\x90\x00", "not a PDF"),
        ("a.md", b"\xff\xfe\x00", "UTF-8"),
        ("a.txt", b"a\x00b", "not a text file"),
        ("a.json", b'{"a": 1}', "list of objects"),
    ],
)
def test_the_content_must_be_what_the_name_says(
    name: str, data: bytes, why: str, tmp_path: Path
) -> None:
    (tmp_path / name).write_bytes(data)
    with pytest.raises(ParseError, match=why):
        check_type(tmp_path / name)


def test_a_file_is_parsed_in_a_process_without_our_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "rules.md").write_text("A cart holds 10 items.")
    seen: dict[str, Any] = {}
    real = subprocess.run

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setenv("SERVER_DATABASE_URL", "secret")
    monkeypatch.setattr("agentic_qa_server.worker.parse.subprocess.run", spy)
    [document] = parse_file(tmp_path / "rules.md")
    assert document.text == "A cart holds 10 items."
    assert "SERVER_DATABASE_URL" not in seen["env"]
    import agentic_qa_server  # the image finds our packages only through PYTHONPATH

    assert Path(seen["env"]["PYTHONPATH"]) == Path(agentic_qa_server.__file__).parents[1]
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 nonsense")
    with pytest.raises(ParseError):
        parse_file(tmp_path / "broken.pdf")


# ---- GitHub --------------------------------------------------------------------------------------


@pytest.fixture
def app_settings(settings: ServerSettings) -> ServerSettings:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    values = {**settings.model_dump(), "github_app_id": "1", "github_private_key": pem}
    return ServerSettings.model_validate(values)


def test_the_install_link_cannot_be_forged_or_kept() -> None:
    state = sign_state("k", {"org": "1"})
    assert read_state("k", state)["org"] == "1"
    body, mac = state.split(".")
    for bad in (f"{body}x.{mac}", f"{body}.{'0' * 64}", "", "."):
        with pytest.raises(GitHubError):
            read_state("k", bad)
    with pytest.raises(GitHubError):
        read_state("other", state)


@respx.mock
def test_a_token_covers_one_repository_only(app_settings: ServerSettings) -> None:
    route = respx.post("https://api.github.com/app/installations/7/access_tokens")
    route.respond(201, json={"token": "ghs", "repositories": [{"full_name": "acme/tests"}]})
    assert GitHub(app_settings).token(7, "acme/tests") == "ghs"
    asked = json.loads(route.calls.last.request.content)
    assert asked["repositories"] == ["tests"] and "administration" not in asked["permissions"]
    with pytest.raises(GitHubError, match="not installed"):
        GitHub(app_settings).token(7, "victim/tests")


API = "https://api.github.com"
SAMPLE = "adarsha89/sample-playwright-test-automation"


def signed_in(*accounts: tuple[int, str]) -> None:
    respx.post("https://github.com/login/oauth/access_token").respond(json={"access_token": "ghu"})
    installations = [{"id": i, "account": {"login": login}} for i, login in accounts]
    respx.get(f"{API}/user/installations").respond(json={"installations": installations})


@pytest.fixture
def no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentic_qa_server.connections.github.COPY_WAIT_S", 0)


@respx.mock
def test_a_copy_of_the_sample_is_created_in_the_customers_account(
    app_settings: ServerSettings, no_wait: None
) -> None:
    signed_in((7, "acme"))
    made = respx.post(f"{API}/repos/{SAMPLE}/generate")
    made.respond(201, json={"full_name": "acme/qa", "default_branch": "main"})
    files = respx.get(f"{API}/repos/acme/qa/branches/main")
    files.side_effect = [httpx.Response(404), httpx.Response(200, json={})]
    token = respx.post(f"{API}/app/installations/7/access_tokens")
    token.respond(201, json={"token": "ghs", "repositories": [{"full_name": "acme/qa"}]})
    got = GitHub(app_settings).create_from_sample("code", "acme/qa")
    assert (got.full_name, got.installation_id, got.from_sample) == ("acme/qa", 7, True)
    request = made.calls.last.request
    assert json.loads(request.content) == {"owner": "acme", "name": "qa", "private": True}
    assert request.headers["authorization"] == "Bearer ghu"  # as the person, with their rights
    assert files.call_count == 2

    token.respond(422)  # the App can't reach the new repository: created, but not connected
    files.side_effect = [httpx.Response(200, json={})]
    assert GitHub(app_settings).create_from_sample("code", "acme/qa").installation_id is None


@respx.mock
def test_a_repository_that_cannot_be_created_says_why(app_settings: ServerSettings) -> None:
    github = GitHub(app_settings)
    signed_in()
    with pytest.raises(NotInstalled):
        github.create_from_sample("code", "acme/qa")
    signed_in((7, "acme"))
    respx.post(f"{API}/repos/{SAMPLE}/generate").respond(403)
    with pytest.raises(GitHubError, match="Repository creation"):
        github.create_from_sample("code", "acme/qa")
    signed_in((7, "acme"), (8, "other"))
    with pytest.raises(NotInstalled):
        github.create_from_sample("code", "third/qa")
    made = respx.post(f"{API}/repos/{SAMPLE}/generate").respond(422)
    with pytest.raises(GitHubError, match="other/qa: the name is taken"):
        github.create_from_sample("code", "Other/qa")
    assert json.loads(made.calls.last.request.content)["owner"] == "other"


def test_only_an_installed_app_gives_rights(settings: ServerSettings) -> None:
    assert GitHub(settings).token_for(Repository(full_name="acme/tests", from_sample=True)) is None


def test_a_copy_gets_the_variables_the_sample_reads() -> None:
    admin = {"name": "admin", "username": "ann"}
    target = {"kind": "external", "base_url": "https://shop.test", "users": [admin]}
    made = {"full_name": "acme/tests", "from_sample": True}

    def env(**extra: Any) -> dict[str, str]:
        config = {"target": {**target, **extra}, "repository": made}
        return repo_env(WorkspaceConfig.model_validate(config))

    assert env() == {
        "SHOPFLOW_USERNAME": "{{user:admin}}",
        "SHOPFLOW_PASSWORD": "{{secret:admin}}",
    }
    assert env(repo_env={"SHOPFLOW_USERNAME": "bob"})["SHOPFLOW_USERNAME"] == "bob"
    assert all(env(users=[]).values())  # the sample refuses an empty password
    own = {"target": target, "repository": {"full_name": "acme/tests"}}
    assert repo_env(WorkspaceConfig.model_validate(own)) == {}


class FakeGitHub:
    def __init__(self, *, drafts: bool = True) -> None:
        self.opened: list[dict[str, Any]] = []
        self.drafts: list[dict[str, Any]] = []
        self.ready: list[int] = []
        self.closed: list[int] = []
        self.supports_drafts = drafts

    def token_for(self, *_: Any) -> str:
        return "ghs_test"

    def pull_request(self, token: str, full_name: str, **values: Any) -> str:
        self.opened.append(values)
        return f"https://github.com/{full_name}/pull/1"

    def open_draft(self, token: str, full_name: str, **values: Any) -> dict[str, Any]:
        self.drafts.append(values)
        title = values["title"] if self.supports_drafts else f"[Draft] {values['title']}"
        url = f"https://github.com/{full_name}/pull/7"
        return {
            "url": url,
            "number": 7,
            "node_id": "PR_7",
            "title": title,
            "draft": self.supports_drafts,
        }

    def mark_ready(self, token: str, full_name: str, number: int) -> None:
        self.ready.append(number)

    def close_pull_request(self, token: str, full_name: str, number: int) -> None:
        self.closed.append(number)


def _before_review(root: Path, commit: str) -> Any:
    """The repository changes as repo_write leaves them: drafted, not approved, not written."""
    from agentic_qa.automation_repo.apply import build_changes
    from agentic_qa.state import WorkflowState
    from tests.engine.test_repo_check import GREEN, SPEC, YES

    changes = build_changes(
        root,
        commit=commit,
        branch="agentic-qa/kan-1-aaaaaaaa",
        contents={SPEC: (root / SPEC).read_text() + "// changed\n"},
        actions={SPEC: "extend"},
    )
    return WorkflowState(
        run_id="a" * 32,
        story_id="KAN-1",
        story="s",
        script_approval=YES,
        execution=GREEN,
        repo_changes=changes,
    )


def test_the_changes_open_as_a_draft_pull_request_before_their_review(
    repo_copy: tuple[Path, str], tmp_path: Path
) -> None:
    from agentic_qa.state import ApprovalDecision
    from tests.automation_repo.conftest import git

    root, commit = repo_copy
    remote = tmp_path / "remote.git"
    git(root, "clone", "-q", "--bare", str(root), str(remote))
    github = FakeGitHub()
    repository = Repository(full_name="acme/tests", branch="main", installation_id=7)
    nodes = make_publish(repository, github, str(remote))(None, root)  # type: ignore[arg-type]
    state = _before_review(root, commit)
    branch = state.repo_changes.branch

    update = nodes["open_pull_request"](state)
    pr = update["pull_request"]
    assert (pr.url, pr.number, pr.draft, pr.state) == (
        "https://github.com/acme/tests/pull/7",
        7,
        True,
        "draft",
    )
    assert github.drafts[0]["head"] == branch and github.drafts[0]["base"] == "main"
    assert "marked ready for review when the changes are approved" in github.drafts[0]["body"]
    # on GitHub: one commit on the run's branch, exactly the reviewed diff, main untouched
    assert git(remote, "rev-parse", "main") == commit
    assert git(remote, "rev-parse", branch) == pr.commit
    assert git(remote, "rev-list", "--count", f"main..{branch}") == "1"
    pushed = git(remote, "diff", "main", branch)
    assert "+// changed" in pushed and pushed.count("diff --git") == 1
    # the clone is as it was: apply_repo_changes writes the files after the approval
    assert git(root, "status", "--porcelain") == ""
    assert git(root, "branch", "--show-current") == "main"
    assert git(root, "branch", "--list", "agentic-qa/*") == ""

    # retried (a crash before the state was saved): the same commit, the push is a no-op
    again = nodes["open_pull_request"](state.model_copy(update={"pull_request": None}))
    assert again["pull_request"].commit == pr.commit
    assert nodes["open_pull_request"](state.model_copy(update={"pull_request": pr})) == {}

    yes = ApprovalDecision(approved=True, reviewer="qa")
    approved = state.model_copy(update={"pull_request": pr, "repo_changes_approval": yes})
    settled = nodes["settle_pull_request"](approved)
    assert github.ready == [7] and github.closed == []
    assert settled["pull_request"].state == "ready"
    assert settled["commit"].url == pr.url  # the run's result links to it
    assert nodes["settle_pull_request"](approved.model_copy(update=settled)) == {}  # once
    # the later commit gate is skipped: the pull request exists
    skipped = nodes["draft_commit"](approved.model_copy(update=settled))
    assert skipped["commit_draft"] is None
    assert "pull request ready" in skipped["events"][0].detail


def test_a_rejected_review_closes_the_draft(repo_copy: tuple[Path, str], tmp_path: Path) -> None:
    from agentic_qa.state import ApprovalDecision
    from tests.automation_repo.conftest import git

    root, commit = repo_copy
    remote = tmp_path / "remote.git"
    git(root, "clone", "-q", "--bare", str(root), str(remote))
    github = FakeGitHub(drafts=False)  # a private repository on GitHub Free
    repository = Repository(full_name="acme/tests", branch="main", installation_id=7)
    nodes = make_publish(repository, github, str(remote))(None, root)  # type: ignore[arg-type]
    state = _before_review(root, commit)
    pr = nodes["open_pull_request"](state)["pull_request"]
    assert (pr.draft, pr.title) == (False, "[Draft] Tests for KAN-1")

    no = ApprovalDecision(approved=False, reviewer="qa")
    settled = nodes["settle_pull_request"](
        state.model_copy(update={"pull_request": pr, "repo_changes_approval": no})
    )
    assert github.closed == [7] and github.ready == []
    assert settled["pull_request"].state == "closed" and "commit" not in settled


def test_a_draft_that_cannot_be_opened_leaves_the_old_way(
    repo_copy: tuple[Path, str], tmp_path: Path
) -> None:
    root, commit = repo_copy
    github = FakeGitHub()
    repository = Repository(full_name="acme/tests", branch="main", installation_id=7)
    missing = str(tmp_path / "no-such-remote.git")
    nodes = make_publish(repository, github, missing)(None, root)  # type: ignore[arg-type]
    update = nodes["open_pull_request"](_before_review(root, commit))
    assert "pull_request" not in update
    assert update["events"][0].detail.startswith("error=git push failed")
    assert github.drafts == []


def test_exactly_the_approved_diff_is_pushed_to_its_own_branch(
    repo_copy: tuple[Path, str], tmp_path: Path, settings: ServerSettings
) -> None:
    from agentic_qa.state import ApprovalDecision
    from tests.automation_repo.conftest import git

    root, commit = repo_copy
    remote = tmp_path / "remote.git"
    git(root, "clone", "-q", "--bare", str(root), str(remote))
    state = written(root, commit)
    passed = TestOutcome(test_id="x", status="passed", duration_ms=1)
    github = FakeGitHub()
    repository = Repository(full_name="acme/tests", branch="main", installation_id=7)
    nodes = make_publish(repository, github, str(remote))(None, root)  # type: ignore[arg-type]
    draft_commit, commit_tests = nodes["draft_commit"], nodes["commit_tests"]

    assert draft_commit(state)["commit_draft"] is None  # never ran in the repo: nothing leaves
    state = state.model_copy(update={"repo_check": RepoCheck(ran=True, outcomes=(passed,))})
    draft = draft_commit(state)["commit_draft"]
    assert isinstance(draft.pull_request, PullRequestDraft) and draft.pull_request.base == "main"
    state = state.model_copy(update={"commit_draft": draft})
    with pytest.raises(Exception, match="without an approval"):
        commit_tests(state)
    assert git(remote, "branch", "--list", "agentic-qa/*") == ""  # rejected: GitHub unchanged

    yes = ApprovalDecision(approved=True, reviewer="qa")
    state = state.model_copy(update={"commit_approval": yes})
    for _ in range(2):  # the message arrived twice
        result = commit_tests(state)["commit"]
        assert result.url.endswith("/pull/1")
    assert git(remote, "rev-parse", "main") == commit
    assert git(remote, "rev-list", "--count", f"main..{draft.branch}") == "1"
    pushed = git(remote, "diff", "main", draft.branch)
    assert "+// changed" in pushed and pushed.count("diff --git") == 1

    (root / "tests/login.spec.ts").write_text("// something else\n")
    detail = commit_tests(state)["events"][0].detail
    assert "changed after approval" in detail


# ---- draft pull requests on GitHub ----------------------------------------------------------

PULLS = f"{API}/repos/acme/tests/pulls"


def _pr(**extra: Any) -> dict[str, Any]:
    pr = {"html_url": "https://github.com/acme/tests/pull/7", "number": 7, "node_id": "PR_7"}
    return {**pr, "title": "Tests for SHOP-11", "draft": True, "state": "open", **extra}


@respx.mock
def test_a_draft_pull_request_is_opened_once(settings: ServerSettings) -> None:
    github = GitHub(settings)
    respx.get(PULLS).respond(200, json=[])
    made = respx.post(PULLS).respond(201, json=_pr())
    opened = github.open_draft(
        "t", "acme/tests", head="agentic-qa/x", base="main", title="Tests for SHOP-11", body="b"
    )
    assert opened == {
        "url": "https://github.com/acme/tests/pull/7",
        "number": 7,
        "node_id": "PR_7",
        "title": "Tests for SHOP-11",
        "draft": True,
    }
    assert json.loads(made.calls.last.request.content)["draft"] is True

    respx.get(PULLS).respond(200, json=[_pr()])  # a retried run finds its own
    github.open_draft("t", "acme/tests", head="agentic-qa/x", base="main", title="T", body="b")
    assert made.call_count == 1


@respx.mock
def test_without_draft_support_the_title_says_draft(settings: ServerSettings) -> None:
    respx.get(PULLS).respond(200, json=[])
    unsupported = {
        "message": "Validation Failed",
        "errors": [{"message": "Draft pull requests are not supported in this repository."}],
    }
    made = respx.post(PULLS)
    made.side_effect = [
        httpx.Response(422, json=unsupported),
        httpx.Response(201, json=_pr(title="[Draft] Tests for SHOP-11", draft=False)),
    ]
    opened = GitHub(settings).open_draft(
        "t", "acme/tests", head="agentic-qa/x", base="main", title="Tests for SHOP-11", body="b"
    )
    assert (opened["draft"], opened["title"]) == (False, "[Draft] Tests for SHOP-11")
    second = json.loads(made.calls.last.request.content)
    assert "draft" not in second and second["title"] == "[Draft] Tests for SHOP-11"


@respx.mock
def test_marking_ready_uses_graphql_for_a_draft(settings: ServerSettings) -> None:
    respx.get(f"{PULLS}/7").respond(200, json=_pr())
    graphql = respx.post(f"{API}/graphql").respond(
        200, json={"data": {"markPullRequestReadyForReview": {"pullRequest": {"isDraft": False}}}}
    )
    patched = respx.patch(f"{PULLS}/7").respond(200, json={})
    GitHub(settings).mark_ready("t", "acme/tests", 7)
    sent = json.loads(graphql.calls.last.request.content)
    assert "markPullRequestReadyForReview" in sent["query"] and sent["variables"] == {"id": "PR_7"}
    assert not patched.called

    respx.get(f"{PULLS}/7").respond(200, json=_pr(draft=False))  # already ready: nothing
    GitHub(settings).mark_ready("t", "acme/tests", 7)
    assert graphql.call_count == 1

    graphql.respond(200, json={"errors": [{"message": "no permission"}]})
    respx.get(f"{PULLS}/7").respond(200, json=_pr())
    with pytest.raises(GitHubError, match="did not mark #7 ready: no permission"):
        GitHub(settings).mark_ready("t", "acme/tests", 7)


@respx.mock
def test_marking_ready_without_draft_support_drops_the_prefix(settings: ServerSettings) -> None:
    respx.get(f"{PULLS}/7").respond(200, json=_pr(draft=False, title="[Draft] Tests for SHOP-11"))
    patched = respx.patch(f"{PULLS}/7").respond(200, json={})
    GitHub(settings).mark_ready("t", "acme/tests", 7)
    assert json.loads(patched.calls.last.request.content) == {"title": "Tests for SHOP-11"}

    respx.get(f"{PULLS}/7").respond(200, json=_pr(state="closed"))
    with pytest.raises(GitHubError, match="is closed, not open"):
        GitHub(settings).mark_ready("t", "acme/tests", 7)


@respx.mock
def test_a_rejected_draft_is_closed_not_merged(settings: ServerSettings) -> None:
    patched = respx.patch(f"{PULLS}/7").respond(200, json={})
    GitHub(settings).close_pull_request("t", "acme/tests", 7)
    assert json.loads(patched.calls.last.request.content) == {"state": "closed"}


@respx.mock
def test_whether_the_app_is_installed_is_asked_as_the_app(app_settings: ServerSettings) -> None:
    found = respx.get(f"{API}/repos/acme/tests/installation")
    found.respond(200, json={"id": 7})
    assert GitHub(app_settings).installed_on("acme/tests")
    assert found.calls.last.request.headers["authorization"].startswith("Bearer ey")  # the JWT
    found.respond(404)
    assert not GitHub(app_settings).installed_on("acme/tests")
    found.respond(500)
    with pytest.raises(GitHubError):
        GitHub(app_settings).installed_on("acme/tests")
