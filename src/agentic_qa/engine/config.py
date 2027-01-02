"""EngineConfig: the configuration of one run, as a plain model (no environment access)."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, NamedTuple, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from agentic_qa.state import DEFAULT_PLAN_SCENARIOS, MAX_PLAN_SCENARIOS

# ai-qe-core builds the first three. Bedrock is built in llm.py: it signs in with an IAM role, so
# it has no API key, and it needs the `server` extra (langchain-aws).
Provider = Literal["ollama", "anthropic", "openai", "bedrock"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/agentic_qa/engine/config.py → project
SANDBOX_ROOT = PROJECT_ROOT / "sandbox"

# The agents that call a model. With USE_OLLAMA_MODEL=true every one of them except the
# Automation Agent (explore + write) runs on Ollama; the Automation Agent always uses
# APP_LLM_PROVIDER + APP_CHAT_MODEL.
MODEL_AGENTS = (
    "requirement",
    "test_design",
    "repo_analysis",
    "repo_write",
    "automation",
    "failure_analysis",
    "self_healing",
)
# The worker of the writing subgraph (agents/write_orchestrator_worker.py). Not one of
# MODEL_AGENTS: it has a model of its own only when APP_WRITE_LLM_PROVIDER is set.
WRITE_AGENT = "automation_write"


class TargetUser(BaseModel):
    """A test user of the application under test. A model sees `name`, `username` and the
    placeholder; only code ever holds the password."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,30}$")  # credentials.<name> in a spec
    username: str = Field(min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
    password: SecretStr
    # true: can log in and do what the first user can, so a scenario explored at the same time
    # as others may get this one. Never for a locked user or one with another role.
    parallel: bool = False

    @property
    def placeholder(self) -> str:
        return f"{{{{secret:{self.name}}}}}"


def origin(url: str) -> str:
    """'https://shop.test/a' -> 'https://shop.test'. Raises ValueError for anything that is
    not an absolute http(s) URL, or that carries a user name or password."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{url!r} is not an http(s) URL")
    if parts.username or parts.password:
        raise ValueError("a URL must not contain a user name or password")
    default = {"http": 80, "https": 443}[parts.scheme]
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    port = "" if parts.port in (None, default) else f":{parts.port}"
    return f"{parts.scheme}://{host}{port}"


class ExploreLimits(NamedTuple):
    """Of the exploration subgraph, per scenario."""

    model_calls: int  # of the first exploration
    coverage_rounds: int  # times it may explore again at a step nothing proves
    coverage_model_calls: int  # of each of those


MAX_COVERAGE_ROUNDS = 60  # Ollama: at most one for each possible drafted step
# A hosted model is paid per token. Five SHOP-15 runs took 18 browser actions per scenario, 27 at
# most for one that passed, exploring again included (gpt-oss:20b, 2026-12-27)
HOSTED_EXPLORE_LIMITS = ExploreLimits(40, 3, 10)


class EngineConfig(BaseModel):
    """Everything one run needs to know. The engine reads nothing else: no environment
    variable, no `.env`. `agentic_qa.config.Settings` fills it for the terminal; the server
    fills it from a workspace (H2), so no server variable can leak into a customer's run."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    # Model (used from Step 3). Both required, never empty: no fallback model.
    llm_provider: Provider
    chat_model: str = Field(min_length=1)
    # true = every agent except the Automation Agent uses Ollama with the model below.
    use_ollama_model: bool = False
    # The writing subgraph's own model (build_write_graph): both, or neither = the Automation
    # Agent's. Only its worker calls a model; its orchestrator and synthesizer are plain code.
    write_llm_provider: Provider | None = None
    write_chat_model: str = ""
    # true = every agent answers through the local `claude` CLI (llm_cli), with APP_CHAT_MODEL
    # when APP_LLM_PROVIDER=anthropic; the explore step too (agents/explore_cli.py, D97)
    use_claude_cli_model: bool = False
    claude_cli_timeout_s: float = Field(default=300.0, gt=0, le=1800)
    ollama_chat_model_when_mostly_ollama_is_used: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=16_384, ge=2048, le=131_072)
    # Ollama only: the longest answer, in tokens; None = until the context is full. A small
    # model can go on for 7000 tokens and 25 minutes without a useful end (2026-12-13).
    ollama_num_predict: int | None = Field(default=None, ge=256, le=32_768)
    # The same for the writer of the tests and of the repo's files (D124: a spec of 6 tests was
    # cut off at 4000 three times, 2026-12-26); None = as above. A good answer took 3830 tokens,
    # its thinking included, and a longer one was cut off at 4000 (SHOP-15, 2026-12-24).
    ollama_write_num_predict: int | None = Field(default=None, ge=256, le=32_768)
    # The same for the test plan and the change plan (D124); None = as ollama_num_predict
    ollama_plan_num_predict: int | None = Field(default=None, ge=256, le=32_768)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    # Ollama only (hosted models: llm.HOSTED_TIMEOUT_S). 120 s: a local
    # qwen2.5:14b-instruct Requirement Agent call took 32-45 s (2026-12-08)
    request_timeout_s: float = Field(default=120.0, gt=0)
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    # Bedrock only. Mumbai: the model ids "in.…" keep a prompt in India
    bedrock_region: str = Field(default="ap-south-1", pattern=r"^[a-z]{2}(-[a-z]+)+-\d$")

    # Controlled environment
    # dev server the agents explore (Step 5); validators below keep it on loopback
    target_base_url: HttpUrl = HttpUrl("http://127.0.0.1:8000")
    # D94: what kind of app the agents' prompts say it is ("a help desk"). One
    # short printable line: it goes into every system prompt (PromptVariable checks it too).
    target_app_description: str = Field(
        default="a web application", min_length=1, max_length=40, pattern=r"^[^\x00-\x1f\x7f]+$"
    )
    target_app_name: str = Field(
        default="the application under test",
        min_length=1,
        max_length=40,
        pattern=r"^[^\x00-\x1f\x7f]+$",
    )
    # false: the app at target_base_url already runs, and its data stays between runs. true: only
    # for exploring; tests run against a fresh copy that execution/throwaway.py starts and drops
    target_throwaway: bool = False
    target_start_path: str = Field(default="/login", pattern=r"^/[^\s\x00-\x1f]*$", max_length=200)
    # other origins the pages may use (a login domain, a CDN)
    target_allowed_origins: tuple[str, ...] = Field(default=(), max_length=20)
    target_users: tuple[TargetUser, ...] = Field(default=(), max_length=20)
    # --repo-tests: variables the team's own config reads, e.g.
    # {"LOGIN_USER": "{{user:admin}}", "LOGIN_PASSWORD": "{{secret:admin}}"}
    repo_test_env: dict[str, str] = Field(default={}, max_length=30)
    # The browser's only way out of an isolated runner (server mode); None = direct
    browser_proxy: str | None = None
    sandbox_dir: Path = SANDBOX_ROOT / "generated_tests"
    mcp_output_dir: Path = SANDBOX_ROOT / "mcp-output"  # Playwright MCP's own files
    # --capture-snapshots (D85/D86): an ARIA snapshot of every page a passing test loads,
    # kept by URL and execution; self-healing of --execute runs reads the newest one
    capture_snapshots: bool = False
    snapshots_dir: Path = SANDBOX_ROOT / "snapshots"
    # --repo-tests (D87): the team repo's tests run in a copy here, never in the clone
    repo_runs_dir: Path = SANDBOX_ROOT / "repo_runs"
    repo_project: str = Field(default="chromium", pattern=r"^[A-Za-z0-9_-]{1,40}$")

    # Automation Agent (Step 6, D26)
    max_explore_calls: int = Field(default=25, ge=5, le=60)  # browser tool calls per run
    max_explore_model_calls: int = Field(default=20, ge=3, le=30)  # 12 cut off checks (D101)
    # true = explore with the subgraph (agents/orchestrator_worker.py). The server sets it with
    # Ollama, and with SERVER_EXPLORE_SUBGRAPH=true for the other models.
    explore_subgraph: bool = False
    # true = the writing subgraph's worker writes a flat Playwright test first and code makes the
    # page objects from it (agents/flat_writer.py). Off: page objects and test in one answer.
    # Only with the subgraph: it writes from what exploring left in the run folder.
    flat_tests: bool = False
    # The subgraph: scenarios explored at the same time, each in its own browser. More than 1
    # only when they can't disturb each other. Never more than there are parallel_users: each
    # has a test user of its own (engine/user_locks.py), as an app may keep data per user.
    explore_workers: int = Field(default=1, ge=1, le=4)
    # The subgraph: test cases that must be explored for the run to go on. The others are left
    # out and named at "Review the tests" (D123). A plan with fewer needs all of its own.
    min_explored_test_cases: int = Field(default=1, ge=1)
    # The subgraph: model calls per scenario before the test case is written from what was seen
    # (one browser call each at most). 40 ended SHOP-15 at the third of its error messages.
    # A hosted model gets less: explore_limits
    max_scenario_model_calls: int = Field(default=80, ge=3, le=150)
    # The subgraph's facts about the app, from earlier runs; None = it keeps none
    explore_memory_file: Path | None = None
    # Debugging only: show the browser window while the agent explores. Off = headless.
    browser_headed: bool = False
    gate_timeout_s: int = Field(default=60, ge=10, le=300)  # per gate command
    # The write step (SHOP-11, 2026-12-17): whole drafts (page objects + every spec), then,
    # per draft, repair rounds that send back only the specs the gate rejected. Specs still
    # failing after the repairs are dropped (named in the run's events) when at least
    # min_gated_fraction of the scenarios passed; 1.0 = every scenario, or the run fails.
    max_write_attempts: int = Field(default=2, ge=1, le=4)
    # 2026-12-19: the writer checks doubtful locators in the live browser (the explore step's
    # tools and browser), per write attempt. 0 = no browser: one tool-free call, as before.
    max_write_tool_calls: int = Field(default=12, ge=0, le=40)
    # Turns, the answer included: more than the browser calls, one a turn. 10 ended a run on AWS
    # before the writer was told to answer (SHOP-20, 2027-01-02)
    max_write_model_calls: int = Field(default=16, ge=2, le=45)
    max_repair_rounds: int = Field(default=3, ge=0, le=5)
    min_gated_fraction: float = Field(default=0.5, ge=0.0, le=1.0)

    # Execution Agent (Step 7, D32). A throwaway app's switches are set HERE, never by your
    # shell: Step 8 seeds bugs and Step 9 drifts the UI on purpose. The app rejects an
    # unknown bug name at start-up, and the run then fails with exit 7 (no results).
    execution_timeout_s: int = Field(default=600, ge=30, le=3600)
    target_bugs: str = Field(default="", pattern=r"^([a-z_]+(,[a-z_]+)*)?$")
    target_ui_variant: Literal["v1", "v2"] = "v1"

    # Failure Analysis Agent (Step 8, D35): one model call per failed test, at most this many
    # per run. Failures beyond the cap get no diagnosis: a human looks, nothing is healed.
    max_diagnoses: int = Field(default=10, ge=1, le=50)

    # Self-Healing Agent (Step 9, D40, D46): only grounded diagnoses at least this confident
    # are healed; at most max_heals tests per round (2 probe runs + 1 re-run each).
    heal_min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    max_heals: int = Field(default=5, ge=1, le=20)

    # Test Design Agent: most test cases in one plan. The prompt states it and the agent
    # refuses a longer plan. The server sets it from the run's own number.
    max_scenarios: int = Field(default=DEFAULT_PLAN_SCENARIOS, ge=1, le=MAX_PLAN_SCENARIOS)

    # Workflow limits
    max_heal_rounds: int = Field(default=1, ge=0, le=3)
    max_clarification_rounds: int = Field(default=1, ge=0, le=3)  # 0 = never ask, stop
    graph_recursion_limit: int = Field(default=40, ge=10, le=200)

    # Step 11 (D60-D65): MCP integrations. Off unless the CLI asks for them; the Jira token
    # goes ONLY into the MCP server subprocess env (tools/mcp_servers.py), never a prompt.
    jira_url: HttpUrl | None = None  # https://<site>.atlassian.net
    jira_email: str = ""
    jira_api_token: SecretStr | None = None
    jira_project: str = Field(default="KAN", pattern=r"^[A-Z][A-Z0-9]{1,9}$")
    # true (server): a story may only come from jira_project, checked in code
    jira_project_only: bool = False
    test_repo_dir: Path = SANDBOX_ROOT / "test-repo"  # D62: never this coaching repo
    # --db-facts (D63): the database file of the app the Automation Agent explored
    target_db_path: Path | None = None
    atlassian_server: str = ""  # an installed mcp-atlassian; "" = the pin, through uvx
    mcp_timeout_s: float = Field(default=60.0, gt=0, le=600)
    # Story sources: Confluence pages (--confluence), read through the same pinned
    # mcp-atlassian, READ-ONLY. Email/token default to the Jira ones (one Atlassian account).
    confluence_url: HttpUrl | None = None  # https://<site>.atlassian.net/wiki
    confluence_email: str = ""
    confluence_api_token: SecretStr | None = None
    # Comma-separated space keys a page must belong to; empty = any space the token can read.
    confluence_spaces: str = Field(default="", pattern=r"^([A-Za-z0-9~_]+(,[A-Za-z0-9~_]+)*)?$")

    # RAG retrieval (plug and play, off by default): background about the application and
    # each scenario for the Test Design and Automation (write) agents. `chroma` = Chroma,
    # opened read-only; the query embedding model MUST be the one that built the index
    # (checked against the collection metadata at start-up). `chroma` needs an index:
    # knowledge_chroma_dir (one local index) or knowledge_sources_file (several). No default.
    knowledge_backend: Literal["none", "chroma"] = "none"
    knowledge_chroma_dir: Path | None = None
    knowledge_collection: str = Field(
        default="app_knowledge", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$"
    )
    knowledge_embedding_model: str = "nomic-embed-text"  # Ollama, at APP_OLLAMA_BASE_URL
    # Several Chroma indexes (local folders and/or Chroma servers), one entry each in a YAML
    # file (knowledge_sources.example.yaml). Set = it replaces knowledge_chroma_dir/_collection.
    knowledge_sources_file: Path | None = None
    # Comma-separated `access` values a chunk may have; `restricted` is never a good idea here.
    knowledge_access: str = Field(default="public,internal", pattern=r"^[a-z]+(,[a-z]+)*$")
    knowledge_top_k: int = Field(default=4, ge=1, le=10)  # chunks per query
    knowledge_max_chunks: int = Field(default=6, ge=1, le=20)  # per message, after merging

    # A map of the app's pages, elements and journeys for the scenario explorer
    # (explore_subgraph), written by `app-knowledge map` in target_app_knowledge_harness.
    # None = off.
    target_map_file: Path | None = None
    # The same map as text, from a customer's own file (hosted app). It wins over the file.
    target_map: str = ""

    # Automation repo analysis (off unless a URL is set AND the CLI gets --automation-repo):
    # the team's Playwright repo is cloned at a pinned commit, ingested into its OWN Chroma
    # collection (never mixed with APP_KNOWLEDGE_*), and the repo_analysis node plans what to
    # reuse, extend or create. Nothing from the clone is ever executed.
    automation_repo_url: str | None = None
    automation_repo_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    # comma-separated URL prefixes a repo may be cloned from
    automation_repo_allowed_prefixes: str = "https://github.com/adarsha89/"
    # private repos: sent as a header by git, never part of a URL or a command line
    automation_repo_token: SecretStr | None = None
    automation_repo_dir: Path = PROJECT_ROOT / "automation_repo"
    automation_index_dir: Path = SANDBOX_ROOT / "automation_index"
    automation_repo_collection: str = Field(
        default="automation_repo", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$"
    )
    # comma-separated git pathspec-like globs (PurePosixPath.full_match)
    automation_repo_include: str = (
        "tests/**,specs/**,e2e/**,pages/**,fixtures/**,utils/**,helpers/**,api/**,data/**,"
        "config/**,*.config.ts,*.config.mjs,*.config.js,tsconfig.json,package.json,README.md"
    )
    automation_repo_exclude: str = (
        "node_modules/**,**/*.lock,package-lock.json,**/*.png,**/*.svg,**/*.jpg,**/.env*"
    )
    automation_top_k: int = Field(default=4, ge=1, le=10)  # chunks per scenario query
    automation_max_chunks: int = Field(default=10, ge=1, le=30)  # per analysis message
    # Characters allowed in one change-plan item's `details` (1200 was too short for an
    # extend that lists seven tests, SHOP-7). At most state.DETAILS_CEILING (10,000).
    automation_max_details: int = Field(default=2000, ge=200, le=10_000)

    # Step 12: Langfuse tracing, off by default (no client, no network). On needs both keys.
    tracing_enabled: bool = False
    tracing_environment: str = Field(default="development", pattern=r"^[a-z0-9_-]{1,40}$")
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    reports_dir: Path = SANDBOX_ROOT / "reports"  # history.jsonl: prompt-version comparison
    # Cost per agent in the report: USD per million tokens. 0 = a local model (Ollama).
    price_input_per_mtok: float = Field(default=0.0, ge=0)
    price_output_per_mtok: float = Field(default=0.0, ge=0)
    # Input a provider keeps between calls (Claude). None = the input's price
    price_cache_read_per_mtok: float | None = Field(default=None, ge=0)
    price_cache_write_per_mtok: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _target_is_usable(self) -> Self:
        url = self.target_base_url
        if self.target_throwaway and (url.scheme != "http" or url.host != "127.0.0.1"):
            raise ValueError(
                "APP_TARGET_BASE_URL must be http://127.0.0.1:<port> with "
                "APP_TARGET_THROWAWAY=true (controlled env)"
            )
        if (url.path or "/") != "/" or url.query or url.fragment:
            raise ValueError("APP_TARGET_BASE_URL must have no path: use APP_TARGET_START_PATH")
        origin(str(url))
        for extra in self.target_allowed_origins:
            if origin(extra) != extra.rstrip("/"):
                raise ValueError("APP_TARGET_ALLOWED_ORIGINS: give scheme://host[:port] only")
        names = [u.name for u in self.target_users]
        if len(names) != len(set(names)):
            raise ValueError("APP_TARGET_USERS: every user needs its own name")
        return self

    @field_validator(
        "sandbox_dir",
        "test_repo_dir",
        "reports_dir",
        "snapshots_dir",
        "repo_runs_dir",
        "mcp_output_dir",
    )
    @classmethod
    def _inside_sandbox(cls, path: Path, info: ValidationInfo) -> Path:
        resolved = path.resolve()  # resolves "..", symlinks
        if not resolved.is_relative_to(SANDBOX_ROOT.resolve()):
            raise ValueError(f"APP_{str(info.field_name).upper()} must be inside {SANDBOX_ROOT}")
        return resolved

    @field_validator("automation_index_dir")
    @classmethod
    def _index_inside_sandbox(cls, path: Path) -> Path:
        resolved = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
        if not resolved.is_relative_to(SANDBOX_ROOT.resolve()):
            raise ValueError(f"APP_AUTOMATION_INDEX_DIR must be inside {SANDBOX_ROOT}")
        return resolved

    @field_validator("automation_repo_dir")
    @classmethod
    def _repo_inside_project(cls, path: Path) -> Path:
        # the clone is data: inside this project (git-ignored), never next to other projects
        resolved = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
        if not resolved.is_relative_to(PROJECT_ROOT) or resolved == PROJECT_ROOT:
            raise ValueError(f"APP_AUTOMATION_REPO_DIR must be a folder inside {PROJECT_ROOT}")
        return resolved

    @model_validator(mode="after")
    def _automation_repo_is_pinned(self) -> Self:
        if self.automation_repo_url and not self.automation_repo_commit:
            raise ValueError(
                "APP_AUTOMATION_REPO_URL needs APP_AUTOMATION_REPO_COMMIT (a full 40-character "
                "commit SHA: a branch can move, a pinned commit makes runs repeatable)"
            )
        return self

    @property
    def automation_repo_configured(self) -> bool:
        return bool(self.automation_repo_url and self.automation_repo_commit)

    @field_validator(
        "knowledge_chroma_dir", "knowledge_sources_file", "target_map_file", "target_db_path"
    )
    @classmethod
    def _from_project_root(cls, path: Path | None) -> Path | None:
        # a relative path means the same file or folder from any working directory
        if path is None:
            return None
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    @model_validator(mode="after")
    def _target_map_is_usable(self) -> Self:
        if (file := self.target_map_file) is None:
            return self
        # `app-knowledge map > file` leaves an empty file behind when it fails
        if not file.is_file() or not file.read_text("utf-8").strip():
            raise ValueError(f"APP_TARGET_MAP_FILE: {file} is missing or empty")
        return self

    @model_validator(mode="after")
    def _mostly_ollama_needs_its_model(self) -> Self:
        if self.use_ollama_model and not self.ollama_chat_model_when_mostly_ollama_is_used:
            raise ValueError(
                "USE_OLLAMA_MODEL=true needs APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA_IS_USED "
                "(the Ollama model for every agent except the Automation Agent)"
            )
        return self

    def model_for(self, agent: str) -> tuple[Provider, str]:
        """(provider, model) the agent calls. USE_OLLAMA_MODEL=true: Ollama for every agent
        except the Automation Agent, which always uses APP_LLM_PROVIDER + APP_CHAT_MODEL.
        WRITE_AGENT: APP_WRITE_LLM_PROVIDER + APP_WRITE_CHAT_MODEL, else the Automation Agent's."""
        if agent == WRITE_AGENT:
            if self.write_llm_provider is not None:
                return self.write_llm_provider, self.write_chat_model
            agent = "automation"
        if agent not in MODEL_AGENTS:
            raise ValueError(f"unknown agent {agent!r}; one of {', '.join(MODEL_AGENTS)}")
        if self.use_ollama_model and agent != "automation":
            return "ollama", self.ollama_chat_model_when_mostly_ollama_is_used
        return self.llm_provider, self.chat_model

    def uses_ollama(self, agent: str) -> bool:
        """True = the agent's model is Ollama, so the Ollama-only workarounds apply to it
        (docs/agentic-test-automation/ollama-fixes.md). Never true for a hosted model."""
        return self.model_for(agent)[0] == "ollama"

    @property
    def app_map(self) -> str:
        """The map for the scenario explorer; "" = none."""
        if self.target_map or self.target_map_file is None:
            return self.target_map
        return self.target_map_file.read_text("utf-8")

    @property
    def uses_explore_subgraph(self) -> bool:
        return self.explore_subgraph and not self.use_claude_cli_model

    @property
    def explore_limits(self) -> ExploreLimits:
        calls = self.max_scenario_model_calls
        if self.uses_ollama("automation"):
            return ExploreLimits(calls, MAX_COVERAGE_ROUNDS, calls)
        hosted = HOSTED_EXPLORE_LIMITS
        return hosted._replace(
            model_calls=min(calls, hosted.model_calls),
            coverage_model_calls=min(calls, hosted.coverage_model_calls),
        )

    @property
    def writes_per_test_case(self) -> bool:
        """A small model writes better one test at a time; a hosted one writes them together."""
        return self.uses_explore_subgraph and self.uses_ollama("automation")

    @property
    def uses_flat_tests(self) -> bool:
        return self.flat_tests and self.writes_per_test_case

    @field_validator("jira_url", "confluence_url")
    @classmethod
    def _https_only(cls, url: HttpUrl | None, info: ValidationInfo) -> HttpUrl | None:
        if url is not None and url.scheme != "https":
            raise ValueError(f"APP_{str(info.field_name).upper()} must be https://")
        return url

    @property
    def jira_configured(self) -> bool:
        return bool(self.jira_url and self.jira_email and self.jira_api_token)

    def confluence_auth(self) -> tuple[str, SecretStr] | None:
        """(email, token) for Confluence: its own, else the Jira ones; None if incomplete."""
        email = self.confluence_email or self.jira_email
        token = self.confluence_api_token or self.jira_api_token
        if self.confluence_url is None or not email or token is None:
            return None
        return email, token

    @property
    def knowledge_embedding_id(self) -> str:
        """`<provider>:<model>`, as Project 2 stores it on the collection."""
        model = self.knowledge_embedding_model
        return model if model.startswith(("openai:", "bedrock:")) else f"ollama:{model}"

    @property
    def knowledge_access_levels(self) -> tuple[str, ...]:
        return tuple(a for a in self.knowledge_access.split(",") if a)

    @property
    def allowed_spaces(self) -> frozenset[str]:
        return frozenset(k for k in self.confluence_spaces.split(",") if k)

    @model_validator(mode="after")
    def _tracing_needs_keys(self) -> Self:
        if self.tracing_enabled and not (self.langfuse_public_key and self.langfuse_secret_key):
            raise ValueError(
                "APP_TRACING_ENABLED=true requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"
            )
        return self

    @model_validator(mode="after")
    def _one_model_switch(self) -> Self:
        if self.use_claude_cli_model and self.use_ollama_model:
            raise ValueError(
                "USE_CLAUDE_CLI_MODEL and USE_OLLAMA_MODEL can't both be true: each one picks "
                "the model the agents use"
            )
        return self

    @model_validator(mode="after")
    def _hosted_provider_needs_key(self) -> Self:
        if self.use_claude_cli_model:  # every agent uses the CLI's own login (D97)
            return self
        key = {"openai": self.openai_api_key, "anthropic": self.anthropic_api_key}
        if self.llm_provider in key and key[self.llm_provider] is None:
            raise ValueError(f"APP_LLM_PROVIDER={self.llm_provider} requires its API key")
        writer = self.write_llm_provider
        if writer in key and key[writer] is None:
            raise ValueError(f"APP_WRITE_LLM_PROVIDER={writer} requires its API key")
        return self

    @model_validator(mode="after")
    def _write_model_is_complete_and_used(self) -> Self:
        if (self.write_llm_provider is None) != (not self.write_chat_model):
            raise ValueError("set both APP_WRITE_LLM_PROVIDER and APP_WRITE_CHAT_MODEL, or neither")
        if self.write_llm_provider is not None and not self.writes_per_test_case:
            raise ValueError(
                "APP_WRITE_LLM_PROVIDER is the writing subgraph's model, which is off: it needs "
                "APP_EXPLORE_SUBGRAPH=true and APP_LLM_PROVIDER=ollama, without the claude CLI"
            )
        return self

    # ---- the application under test --------------------------------------------------------

    @property
    def target_origin(self) -> str:
        return origin(str(self.target_base_url))

    @property
    def target_origins(self) -> tuple[str, ...]:
        """Every origin a page may load from; the app's own first."""
        extra = (origin(o) for o in self.target_allowed_origins)
        return tuple(dict.fromkeys([self.target_origin, *extra]))

    @property
    def target_start_url(self) -> str:
        return f"{self.target_origin}{self.target_start_path}"

    @property
    def usernames(self) -> dict[str, str]:
        """credentials.<name> in a spec -> the user name it stands for."""
        return {u.name: u.username for u in self.target_users}

    @property
    def parallel_users(self) -> tuple[TargetUser, ...]:
        """The users that can stand in for each other: the first one and those marked parallel."""
        return tuple(u for i, u in enumerate(self.target_users) if i == 0 or u.parallel)

    @property
    def explore_at_once(self) -> int:
        """explore_workers, but no more than there are users for them. No test users: no login,
        so nothing to run out of."""
        return min(self.explore_workers, len(self.parallel_users) or self.explore_workers)

    def as_user(self, user: TargetUser) -> Self:
        """These settings for one scenario: `user` first, and none of the other parallel ones."""
        others = tuple(u for u in self.target_users if u not in self.parallel_users)
        return self.model_copy(update={"target_users": (user, *others)})

    def typed_secrets(self) -> Mapping[str, SecretStr]:
        """placeholder -> value: what the browser gets when a model types the placeholder."""
        return {u.placeholder: u.password for u in self.target_users}

    def secret_values(self) -> list[str]:
        """Every value that must never reach a prompt, a trace, a report or a ticket."""
        found = [
            *(u.password for u in self.target_users),
            self.jira_api_token,
            self.confluence_api_token,
            self.langfuse_secret_key,
            self.openai_api_key,
            self.anthropic_api_key,
            self.automation_repo_token,
        ]
        values = [s.get_secret_value() for s in found if s is not None]
        return [v for v in dict.fromkeys(values) if v]

    # ---- folders ---------------------------------------------------------------------------

    def in_work_dir(self, root: Path) -> Self:
        """The same configuration with every folder the run writes to under `root` (inside
        sandbox/), so two runs never share a file."""
        paths = {
            "sandbox_dir": "generated_tests",
            "snapshots_dir": "snapshots",
            "repo_runs_dir": "repo_runs",
            "test_repo_dir": "test-repo",
            "reports_dir": "reports",
            "mcp_output_dir": "mcp-output",
            "automation_repo_dir": "automation_repo",
            "automation_index_dir": "automation_index",
        }
        resolved = root.resolve()
        if not resolved.is_relative_to(SANDBOX_ROOT.resolve()) or resolved == SANDBOX_ROOT:
            raise ValueError(f"a work folder must be inside {SANDBOX_ROOT}")
        return self.model_copy(update={k: resolved / v for k, v in paths.items()})
