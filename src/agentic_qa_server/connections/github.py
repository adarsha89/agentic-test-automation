"""GitHub App (H9): short-lived tokens for ONE repository, branches and pull requests.

Never a push to the default branch, never a token in a URL, a command line or the run state."""

import hashlib
import hmac
import json
import time
import uuid
from base64 import urlsafe_b64decode, urlsafe_b64encode
from typing import Any

import httpx
import jwt

from agentic_qa.state import DRAFT_TITLE_PREFIX
from agentic_qa_server.schemas import Repository
from agentic_qa_server.settings import ServerSettings

API = "https://api.github.com"
COPY_TRIES, COPY_WAIT_S = 10, 1.0


def _opened(pr: dict[str, Any]) -> dict[str, Any]:
    return {
        "url": str(pr["html_url"]),
        "number": int(pr["number"]),
        "node_id": str(pr.get("node_id", "")),
        "title": str(pr.get("title", "")),
        "draft": bool(pr.get("draft", False)),
    }


class GitHubError(RuntimeError):
    """Safe to show."""


class NotInstalled(GitHubError):
    """The person has the App on no account that fits."""


def sign_state(secret: str, data: dict[str, str]) -> str:
    """The install link's `state`: GitHub sends it back, so nobody else can start a callback."""
    body = urlsafe_b64encode(
        json.dumps({**data, "exp": int(time.time()) + 900, "n": uuid.uuid4().hex}).encode()
    ).decode()
    return f"{body}.{hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()}"


def read_state(secret: str, state: str) -> dict[str, str]:
    body, _, mac = state.partition(".")
    expected = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not secret or not hmac.compare_digest(mac.encode(), expected.encode()):
        raise GitHubError("this link is not valid: start again from Settings")
    data: dict[str, Any] = json.loads(urlsafe_b64decode(body))
    if data["exp"] < time.time():
        raise GitHubError("this link has expired: start again from Settings")
    return {k: str(v) for k, v in data.items()}


class GitHub:
    def __init__(self, settings: ServerSettings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._client = client or httpx.Client(timeout=30, follow_redirects=False)

    def _request(self, method: str, path: str, token: str, **kwargs: Any) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            return self._client.request(method, f"{API}{path}", headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise GitHubError(f"GitHub did not answer ({type(exc).__name__})") from exc

    def _call(
        self,
        method: str,
        path: str,
        token: str,
        *,
        problems: dict[int, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        answer = self._request(method, path, token, **kwargs)
        if problems and answer.status_code in problems:
            raise GitHubError(problems[answer.status_code])
        if answer.status_code in (401, 403, 404):
            raise GitHubError("GitHub refused: check that the App is installed on the repository")
        if answer.status_code >= 400:
            raise GitHubError(f"GitHub answered {answer.status_code}")
        return answer.json()

    def _app_token(self) -> str:
        if not self.settings.github_configured:
            raise GitHubError("this server has no GitHub App configured")
        now = int(time.time())
        claims = {"iat": now - 60, "exp": now + 540, "iss": self.settings.github_app_id}
        key = self.settings.github_private_key.get_secret_value().replace("\\n", "\n")
        return jwt.encode(claims, key, algorithm="RS256")

    def installed_on(self, full_name: str) -> bool:
        """Whether the App is installed on this repository, asked as the App. It says nothing
        about who may use that installation: the callback still finds it through the person
        who signs in (installation_of_user)."""
        answer = self._request("GET", f"/repos/{full_name}/installation", self._app_token())
        if answer.status_code == 404:
            return False
        if answer.status_code >= 400:
            raise GitHubError(f"GitHub answered {answer.status_code}")
        return True

    def token_for(self, repository: Repository) -> str | None:
        """None: no rights of its own, so only a public repository can be read."""
        if repository.installation_id is not None:
            return self.token(repository.installation_id, repository.full_name)
        return None

    def token(self, installation_id: int, full_name: str) -> str:
        """One hour, this repository only, and only what we need."""
        body = {
            "repositories": [full_name.split("/")[1]],
            "permissions": {"contents": "write", "pull_requests": "write", "metadata": "read"},
        }
        path = f"/app/installations/{installation_id}/access_tokens"
        found = self._call("POST", path, self._app_token(), json=body)
        names = {r["full_name"].lower() for r in found.get("repositories", [])}
        if names != {full_name.lower()}:  # same repo name under another owner
            raise GitHubError("the App is not installed on this repository")
        return str(found["token"])

    def _user_token(self, code: str) -> str:
        """Acts as the person who came back: at most their rights AND the App's. Never stored."""
        s = self.settings
        try:
            answer = self._client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": s.github_client_id,
                    "client_secret": s.github_client_secret.get_secret_value(),
                    "code": code,
                },
            )
            return str(answer.json()["access_token"])
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise GitHubError("GitHub sign-in failed: start again from Settings") from exc

    def create_from_sample(self, code: str, wanted: str) -> Repository:
        """A private copy of the sample, made as the person who came back.
        `wanted` is "account/name": their own account or an organisation of theirs."""
        owner, _, name = wanted.partition("/")
        token = self._user_token(code)
        found = [
            i
            for i in self._call("GET", "/user/installations?per_page=100", token)["installations"]
            if i["account"]["login"].lower() == owner.lower()
        ]
        if not found:
            raise NotInstalled(
                f"the GitHub App is not installed on {owner}, or you have no access there"
            )
        app_id, account = int(found[0]["id"]), found[0]["account"]["login"]
        refused = f"GitHub did not let you create a repository in {account}"
        made = self._call(
            "POST",
            f"/repos/{self.settings.sample_repository}/generate",
            token,
            json={"owner": account, "name": name, "private": True},
            problems={
                403: f"{refused}. The GitHub App needs the permission Repository creation (read "
                "and write), approved by an owner of the account, and you must be allowed to "
                "create repositories there.",
                404: f"{refused}, or the sample repository is not available",
                422: f"GitHub can't create {account}/{name}: the name is taken or not allowed",
            },
        )
        full_name, branch = str(made["full_name"]), str(made.get("default_branch") or "main")
        self._wait_for_files(token, full_name, branch)
        installation: int | None = app_id
        try:
            self.token(app_id, full_name)
        except GitHubError:  # the App has "only select repositories", without this one
            installation = None
        return Repository(
            full_name=full_name, branch=branch, installation_id=installation, from_sample=True
        )

    def _wait_for_files(self, token: str, full_name: str, branch: str) -> None:
        """GitHub answers before it has copied the files. Late is no error: the test of the
        connection, which follows, says what is wrong."""
        for _ in range(COPY_TRIES):
            try:
                self._call("GET", f"/repos/{full_name}/branches/{branch}", token)
                return
            except GitHubError:
                time.sleep(COPY_WAIT_S)

    def installation_of_user(self, code: str, full_name: str) -> int:
        """Install callback: the installation that THE PERSON who came back can reach and that
        covers this repository. The id in the callback's URL is never trusted."""
        token = self._user_token(code)
        for installation in self._call("GET", "/user/installations?per_page=100", token)[
            "installations"
        ]:
            path = f"/user/installations/{installation['id']}/repositories?per_page=100"
            for page in range(1, 11):
                repos = self._call("GET", f"{path}&page={page}", token)["repositories"]
                for repo in repos:
                    if repo["full_name"].lower() == full_name.lower() and (
                        repo.get("permissions", {}).get("push")
                    ):
                        return int(installation["id"])
                if len(repos) < 100:
                    break
        raise GitHubError(f"the App is not installed on {full_name}, or you can't write to it")

    def pull_request(
        self, token: str, full_name: str, *, head: str, base: str, title: str, body: str
    ) -> str:
        """The URL. Looks first: the same message may arrive twice."""
        owner = full_name.split("/")[0]
        found = self._call(
            "GET",
            f"/repos/{full_name}/pulls",
            token,
            params={"head": f"{owner}:{head}", "base": base, "state": "all"},
        )
        if found:
            return str(found[0]["html_url"])
        created = self._call(
            "POST",
            f"/repos/{full_name}/pulls",
            token,
            json={"title": title, "body": body, "head": head, "base": base},
        )
        return str(created["html_url"])

    def open_draft(
        self, token: str, full_name: str, *, head: str, base: str, title: str, body: str
    ) -> dict[str, Any]:
        """A draft pull request: {url, number, node_id, title, draft}. Looks first: a run that
        is retried finds its own. GitHub has no drafts for some repositories (private ones on
        GitHub Free answer 422): then a normal one, its title starting with "[Draft] "."""
        owner = full_name.split("/")[0]
        found = self._call(
            "GET",
            f"/repos/{full_name}/pulls",
            token,
            params={"head": f"{owner}:{head}", "base": base, "state": "open"},
        )
        if found:
            return _opened(found[0])
        fields = {"title": title, "body": body, "head": head, "base": base}
        answer = self._request(
            "POST", f"/repos/{full_name}/pulls", token, json={**fields, "draft": True}
        )
        if answer.status_code == 422 and "draft" in answer.text.lower():
            fields["title"] = f"{DRAFT_TITLE_PREFIX}{title}"[:256]
            return _opened(self._call("POST", f"/repos/{full_name}/pulls", token, json=fields))
        if answer.status_code in (401, 403, 404):
            raise GitHubError("GitHub refused: check that the App is installed on the repository")
        if answer.status_code >= 400:
            raise GitHubError(f"GitHub answered {answer.status_code}")
        return _opened(answer.json())

    def mark_ready(self, token: str, full_name: str, number: int) -> None:
        """Ready for review. A draft: GraphQL (REST can't change it). Opened without draft
        support: the "[Draft] " title prefix goes. Already ready: nothing to do."""
        pr = self._call("GET", f"/repos/{full_name}/pulls/{number}", token)
        if pr.get("state") != "open":
            raise GitHubError(f"pull request #{number} is {pr.get('state')}, not open")
        if pr.get("draft"):
            mutation = (
                "mutation($id: ID!) { markPullRequestReadyForReview(input: {pullRequestId: $id})"
                " { pullRequest { isDraft } } }"
            )
            answer = self._call(
                "POST",
                "/graphql",
                token,
                json={"query": mutation, "variables": {"id": pr["node_id"]}},
            )
            if answer.get("errors"):
                message = str(answer["errors"][0].get("message", "unknown error"))[:200]
                raise GitHubError(f"GitHub did not mark #{number} ready: {message}")
        title = str(pr.get("title", ""))
        if title.startswith(DRAFT_TITLE_PREFIX):
            patch = {"title": title.removeprefix(DRAFT_TITLE_PREFIX)}
            self._call("PATCH", f"/repos/{full_name}/pulls/{number}", token, json=patch)

    def close_pull_request(self, token: str, full_name: str, number: int) -> None:
        """Closed, not merged; the branch stays (GitHub offers to delete it)."""
        patch = {"state": "closed"}
        self._call("PATCH", f"/repos/{full_name}/pulls/{number}", token, json=patch)
