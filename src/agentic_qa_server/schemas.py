"""What customers configure and ask for. No secret is ever part of these: passwords and tokens
are stored separately (Secret) and named here only by where they belong."""

import base64
import binascii
import re
import uuid
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from agentic_qa.engine.config import origin
from agentic_qa.integrations.jira import ISSUE_KEY
from agentic_qa.integrations.sources import MAX_SOURCES
from agentic_qa.state import MAX_PLAN_SCENARIOS

Role = Literal["viewer", "tester", "reviewer", "admin"]
RANK: dict[str, int] = {"viewer": 0, "tester": 1, "reviewer": 2, "admin": 3}
Line = Annotated[
    str, StringConstraints(strip_whitespace=True, max_length=200, pattern=r"^[^\x00-\x1f\x7f]*$")
]
Name = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$"
    ),
]
UserKey = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,30}$")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


# ---- organisation settings ----------------------------------------------------------------

MAX_LOGO = 150_000  # bytes; as base64 it still fits in one request (api.app.MAX_BODY)
# No SVG: it can hold scripts and links.
LOGO_TYPES = {
    "image/png": re.compile(rb"\x89PNG\r\n\x1a\n"),
    "image/jpeg": re.compile(rb"\xff\xd8\xff"),
    "image/webp": re.compile(rb"RIFF.{4}WEBP", re.DOTALL),
}


class Logo(Model):
    """A small image as a data: URL. The browser shows it from there, so no public file exists."""

    logo: str

    @field_validator("logo")
    @classmethod
    def _image(cls, value: str) -> str:
        head, _, data = value.partition(";base64,")
        signature = LOGO_TYPES.get(head.removeprefix("data:"))
        if signature is None or not head.startswith("data:"):
            raise ValueError("use a PNG, JPEG or WebP image")
        try:
            image = base64.b64decode(data, validate=True)
        except binascii.Error:
            raise ValueError("the image is damaged: choose it again") from None
        if len(image) > MAX_LOGO:
            raise ValueError(f"the image is larger than {MAX_LOGO // 1000} KB")
        if not signature.match(image):
            raise ValueError("the file is not the kind of image it says it is")
        return value


# ---- workspace settings -------------------------------------------------------------------


class TestUser(Model):
    name: UserKey
    username: Name


class Target(Model):
    # demo: the settings in target_app/target.json; the rest of these are for your own app
    kind: Literal["demo", "external"] = "demo"
    name: Annotated[str, StringConstraints(min_length=1, max_length=40)] = "Demo shop"
    description: Annotated[str, StringConstraints(min_length=1, max_length=40)] = "a web shop"
    base_url: str = ""
    start_path: str = Field(default="/login", pattern=r"^/[^\s\x00-\x1f]*$", max_length=200)
    allowed_origins: tuple[str, ...] = Field(default=(), max_length=20)
    users: tuple[TestUser, ...] = Field(default=(), max_length=10)
    # variables the customer's own Playwright config reads ({{user:NAME}}, {{secret:NAME}})
    repo_env: dict[str, str] = Field(default={}, max_length=30)
    # demo only: the drifted UI and seeded bugs, to see healing and bug reports at work
    demo_variant: Literal["v1", "v2"] = "v1"

    @field_validator("base_url")
    @classmethod
    def _url(cls, value: str) -> str:
        return origin(value) if value else ""

    @field_validator("allowed_origins")
    @classmethod
    def _origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(origin(v) for v in value))

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if self.kind == "external" and not self.base_url:
            raise ValueError("enter the URL of your application")
        names = [u.name for u in self.users]
        if len(names) != len(set(names)):
            raise ValueError("every test user needs its own name")
        return self


class ChromaServer(Model):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
    host: str = Field(pattern=r"^[A-Za-z0-9.-]{1,253}$")
    port: int = Field(default=443, ge=1, le=65535)
    ssl: bool = True
    tenant: Name = "default_tenant"
    database: Name = "default_database"
    collection: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$")
    embedding_model: Name = "nomic-embed-text"
    token_header: Literal["Authorization", "X-Chroma-Token"] = "Authorization"  # noqa: S105
    unlabelled_is_internal: bool = False


class Atlassian(Model):
    url: str
    email: Name

    @field_validator("url")
    @classmethod
    def _https(cls, value: str) -> str:
        # Atlassian Cloud only: a fixed suffix also means the address is never an internal one
        if not re.fullmatch(r"https://[a-z0-9][a-z0-9-]{0,62}\.atlassian\.net/?", value):
            raise ValueError("use your Atlassian Cloud address: https://your-site.atlassian.net")
        return value.rstrip("/")


class Jira(Atlassian):
    project: str = Field(pattern=r"^[A-Z][A-Z0-9]{1,9}$")


class Confluence(Atlassian):
    # an empty choice means no space, not every space
    spaces: tuple[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9~_]+$")], ...] = Field(
        min_length=1, max_length=20
    )


class Repository(Model):
    full_name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
    branch: str = Field(default="main", pattern=r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,199}$")
    project: str = Field(default="chromium", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    # set by the GitHub App's install callback only, after checking who installed it
    installation_id: int | None = None
    # made from the sample repository: only says which variables its tests read
    from_sample: bool = False

    @property
    def url(self) -> str:
        return f"https://github.com/{self.full_name}.git"


class AppMap(Model):
    """The app's pages, elements and journeys, from the customer's own knowledge graph. The
    scenario explorer gets all of it with every test case, so it must stay short."""

    name: str = Field(max_length=200, pattern=r"^[^/\\\x00-\x1f\x7f]+\.(?i:md|txt)$")
    text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=20_000,
            pattern=r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]*$",
        ),
    ]


class WorkspaceConfig(Model):
    target: Target = Target()
    app_map: AppMap | None = None
    chroma: tuple[ChromaServer, ...] = Field(default=(), max_length=5)
    jira: Jira | None = None
    confluence: Confluence | None = None
    repository: Repository | None = None
    max_heal_rounds: int = Field(default=1, ge=0, le=3)
    max_clarification_rounds: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [c.name for c in self.chroma]
        if len(names) != len(set(names)):
            raise ValueError("every knowledge server needs its own name")
        return self

    def secret_names(self) -> set[str]:
        """The secrets these settings use: anything else is not accepted."""
        names = {f"chroma.{c.name}" for c in self.chroma}
        names |= {f"target.{u.name}" for u in self.target.users}
        names |= {n for n, on in (("jira", self.jira), ("confluence", self.confluence)) if on}
        return names


CONNECTION = re.compile(r"target|jira|confluence|repository|chroma\.[A-Za-z0-9._-]{1,63}")


# ---- runs -----------------------------------------------------------------------------------


class NewRun(Model):
    mode: Literal["create", "rerun", "repo_tests"]
    title: Line = ""
    # create: up to four sources in total
    story: str = Field(default="", max_length=20_000)
    uploads: tuple[uuid.UUID, ...] = ()
    jira: str | None = None
    confluence: tuple[Annotated[str, StringConstraints(max_length=500)], ...] = ()
    # which part of the story to test, in the customer's words; "": every criterion
    focus: str = Field(default="", max_length=500)
    use_repository: bool = False
    open_pull_request: bool = False
    file_bugs: bool = False
    # most test cases of this run; None: SERVER_DEFAULT_SCENARIOS (4)
    max_scenarios: int | None = Field(default=None, ge=1, le=MAX_PLAN_SCENARIOS)
    # rerun / repo_tests
    source_run: uuid.UUID | None = None
    tests: tuple[Annotated[str, StringConstraints(min_length=1, max_length=200)], ...] = Field(
        default=(), max_length=50
    )
    branch: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._][A-Za-z0-9._/-]{0,199}$")
    # a check of the workflow itself: canned agents, no model, no browser
    dry_run: bool = False

    @field_validator("jira")
    @classmethod
    def _key(cls, value: str | None) -> str | None:
        if value is not None and not ISSUE_KEY.fullmatch(value):
            raise ValueError("a Jira issue key looks like KAN-7")
        return value

    @model_validator(mode="after")
    def _fits_the_mode(self) -> Self:
        count = bool(self.story.strip()) + len(self.uploads) + bool(self.jira)
        count += len(self.confluence)
        if self.mode == "create" and not 1 <= count <= MAX_SOURCES:
            raise ValueError(f"give 1 to {MAX_SOURCES} story sources")
        if self.mode != "create" and count:
            raise ValueError("story sources belong to a run that creates tests")
        if self.mode != "create" and self.focus.strip():
            raise ValueError("what to cover belongs to a run that creates tests")
        if self.mode == "rerun" and self.source_run is None:
            raise ValueError("choose the run whose tests to run again")
        if self.open_pull_request and not (self.use_repository or self.mode == "repo_tests"):
            raise ValueError("a pull request needs your repository")
        if self.dry_run and (self.mode != "create" or self.jira or self.confluence):
            raise ValueError("a dry run takes only typed text or files")
        if self.dry_run and self.use_repository:
            raise ValueError("a dry run does not touch your repository")
        return self


class BugText(Model):
    """A bug as the reviewer edited it in the "File these as bugs" dialog."""

    # the scenarios of one cause: one bug for them all
    scenario_ids: list[Annotated[str, StringConstraints(pattern=r"^SC-\d+$", max_length=20)]] = (
        Field(min_length=1, max_length=20)
    )
    summary: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=4000)


class Decision(Model):
    """question_id and content_hash: what the person was looking at. If either is no longer
    the open question, nothing happens (409)."""

    question_id: str = Field(max_length=100)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved: bool | None = None
    answer: str | None = Field(default=None, min_length=1, max_length=500)
    comment: str = Field(default="", max_length=1000)
    # "Review the tests" / "Review the failed run": send the tests back to be rewritten as
    # the comment asks
    request_changes: bool = False
    # "Review the failed run": look for a repair, then ask again
    try_healing: bool = False
    # "Review the tests": file these bugs now (one per mismatch shown), then review again
    file_bugs: list[BugText] = Field(default_factory=list, max_length=20)


UPLOAD_LIMITS: dict[str, tuple[frozenset[str], int]] = {
    "story": (frozenset({".md", ".txt", ".pdf"}), 1_000_000),
    "knowledge": (
        frozenset({".md", ".txt", ".pdf", ".json", ".html", ".csv"}),
        20_000_000,
    ),
}
MAX_KNOWLEDGE_FILES = 500
