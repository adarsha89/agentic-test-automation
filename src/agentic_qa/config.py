"""Typed settings for the agent system, read once from the environment and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from ai_qe_core.models import Provider
from pydantic import (
    AliasChoices,
    Field,
    HttpUrl,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/agentic_qa/config.py → project
SANDBOX_ROOT = PROJECT_ROOT / "sandbox"
# Later files win: .env.local (your personal values, gitignored) overrides .env. An empty
# value never overrides (env_ignore_empty); real environment variables beat both files.
ENV_FILES = (PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local")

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


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,  # absolute: works from any working directory
        env_prefix="APP_",
        env_ignore_empty=True,  # `APP_CHAT_MODEL=` in .env means "use the default"
        extra="ignore",
        frozen=True,  # settings can't be changed after start-up
    )

    # Model (used from Step 3). Both required, never empty: no fallback model.
    llm_provider: Provider
    chat_model: str = Field(min_length=1)
    # true = every agent except the Automation Agent uses Ollama with the model below.
    use_ollama_model: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "APP_USE_OLLAMA_MODEL", "USE_OLLAMA_MODEL", "use_ollama_model"
        ),
    )
    # true = every agent answers through the local `claude` CLI (llm_cli), with APP_CHAT_MODEL
    # when APP_LLM_PROVIDER=anthropic; the explore step too (agents/explore_cli.py, D97)
    use_claude_cli_model: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "APP_USE_CLAUDE_CLI_MODEL", "USE_CLAUDE_CLI_MODEL", "use_claude_cli_model"
        ),
    )
    claude_cli_timeout_s: float = Field(default=300.0, gt=0, le=1800)
    ollama_chat_model_when_mostly_ollama_is_used: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=16_384, ge=2048, le=131_072)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    # Ollama only (hosted models keep the client default, 60 s). 120 s: a local
    # qwen2.5:14b-instruct Requirement Agent call took 32-45 s (2026-12-08)
    request_timeout_s: float = Field(default=120.0, gt=0)
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
    )

    # Controlled environment
    # dev server the agents explore (Step 5); validators below keep it on loopback
    target_base_url: HttpUrl = HttpUrl("http://127.0.0.1:8000")
    # D94: what kind of app the agents' prompts say it is ("a web shop" for ShopFlow). One
    # short printable line: it goes into every system prompt (PromptVariable checks it too).
    target_app_description: str = Field(
        default="a web application", min_length=1, max_length=40, pattern=r"^[^\x00-\x1f\x7f]+$"
    )
    sandbox_dir: Path = SANDBOX_ROOT / "generated_tests"
    # --capture-snapshots (D85/D86): an ARIA snapshot of every page a passing test loads,
    # kept by URL and execution; self-healing of --execute runs reads the newest one
    capture_snapshots: bool = False
    snapshots_dir: Path = SANDBOX_ROOT / "snapshots"
    # --repo-tests (D87): the team repo's tests run in a copy here, never in the clone
    repo_runs_dir: Path = SANDBOX_ROOT / "repo_runs"
    repo_project: str = Field(default="chromium", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    # The ShopFlow you explore was seeded with this password (SHOPFLOW_DEMO_PASSWORD there).
    # The model never sees it: it types {{DEMO_PASSWORD}} and SecretFiller swaps it (D24).
    demo_password: SecretStr = SecretStr("")

    # Automation Agent (Step 6, D26)
    max_explore_calls: int = Field(default=25, ge=5, le=60)  # browser tool calls per run
    max_explore_model_calls: int = Field(default=20, ge=3, le=30)  # 12 cut off checks (D101)
    # Debugging only: show the browser window while the agent explores. Off = headless.
    browser_headed: bool = False
    gate_timeout_s: int = Field(default=60, ge=10, le=300)  # per gate command

    # Execution Agent (Step 7, D32). The run's ShopFlow switches are set HERE, never by your
    # shell: Step 8 seeds bugs and Step 9 drifts the UI on purpose. ShopFlow rejects an
    # unknown bug name at start-up, and the run then fails with exit 7 (no results).
    execution_timeout_s: int = Field(default=600, ge=30, le=3600)
    target_bugs: str = Field(default="", pattern=r"^([a-z_]+(,[a-z_]+)*)?$")  # E2E_SHOPFLOW_BUGS
    target_ui_variant: Literal["v1", "v2"] = "v1"  # E2E_SHOPFLOW_UI_VARIANT

    # Failure Analysis Agent (Step 8, D35): one model call per failed test, at most this many
    # per run. Failures beyond the cap get no diagnosis: a human looks, nothing is healed.
    max_diagnoses: int = Field(default=10, ge=1, le=50)

    # Self-Healing Agent (Step 9, D40, D46): only grounded diagnoses at least this confident
    # are healed; at most max_heals tests per round (2 probe runs + 1 re-run each).
    heal_min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    max_heals: int = Field(default=5, ge=1, le=20)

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
    test_repo_dir: Path = SANDBOX_ROOT / "test-repo"  # D62: never this coaching repo
    # D63: the DB the dev ShopFlow was seeded into (the one the Automation Agent explored)
    target_db_path: Path = PROJECT_ROOT / "target_app" / ".data" / "shopflow.db"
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
        default="shopflow", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$"
    )
    knowledge_embedding_model: str = "nomic-embed-text"  # Ollama, at APP_OLLAMA_BASE_URL
    # Several Chroma indexes (local folders and/or Chroma servers), one entry each in a YAML
    # file (knowledge_sources.example.yaml). Set = it replaces knowledge_chroma_dir/_collection.
    knowledge_sources_file: Path | None = None
    # Comma-separated `access` values a chunk may have; `restricted` is never a good idea here.
    knowledge_access: str = Field(default="public,internal", pattern=r"^[a-z]+(,[a-z]+)*$")
    knowledge_top_k: int = Field(default=4, ge=1, le=10)  # chunks per query
    knowledge_max_chunks: int = Field(default=6, ge=1, le=20)  # per message, after merging

    # Automation repo analysis (off unless a URL is set AND the CLI gets --automation-repo):
    # the team's Playwright repo is cloned at a pinned commit, ingested into its OWN Chroma
    # collection (never mixed with APP_KNOWLEDGE_*), and the repo_analysis node plans what to
    # reuse, extend or create. Nothing from the clone is ever executed.
    automation_repo_url: str | None = None
    automation_repo_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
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
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL"
    )
    reports_dir: Path = SANDBOX_ROOT / "reports"  # history.jsonl: prompt-version comparison
    # Cost per agent in the report: USD per million tokens. 0 = a local model (Ollama).
    price_input_per_mtok: float = Field(default=0.0, ge=0)
    price_output_per_mtok: float = Field(default=0.0, ge=0)

    @field_validator("target_base_url")
    @classmethod
    def _loopback_only(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != "http" or url.host != "127.0.0.1":
            raise ValueError("APP_TARGET_BASE_URL must be http://127.0.0.1:<port> (controlled env)")
        return url

    @field_validator(
        "sandbox_dir", "test_repo_dir", "reports_dir", "snapshots_dir", "repo_runs_dir"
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

    @field_validator("knowledge_chroma_dir", "knowledge_sources_file")
    @classmethod
    def _from_project_root(cls, path: Path | None) -> Path | None:
        # a relative path means the same file or folder from any working directory
        if path is None:
            return None
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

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
        except the Automation Agent, which always uses APP_LLM_PROVIDER + APP_CHAT_MODEL."""
        if agent not in MODEL_AGENTS:
            raise ValueError(f"unknown agent {agent!r}; one of {', '.join(MODEL_AGENTS)}")
        if self.use_ollama_model and agent != "automation":
            return "ollama", self.ollama_chat_model_when_mostly_ollama_is_used
        return self.llm_provider, self.chat_model

    def uses_ollama(self, agent: str) -> bool:
        """True = the agent's model is Ollama, so the Ollama-only workarounds apply to it
        (docs/agentic-test-automation/ollama-fixes.md). Never true for a hosted model."""
        return self.model_for(agent)[0] == "ollama"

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
        return f"ollama:{self.knowledge_embedding_model}"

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
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
