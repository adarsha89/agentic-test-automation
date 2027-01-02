"""Settings of the server's own processes, from SERVER_* variables. They configure the platform;
a customer's run never reads them (H2): worker/config.py copies over exactly what it needs."""

from functools import lru_cache
from typing import Any, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_qa.engine.config import Provider
from agentic_qa.state import DEFAULT_PLAN_SCENARIOS, MAX_PLAN_SCENARIOS

RUN_TIMEOUT_S = 3600
OLLAMA_RUN_TIMEOUT_S = 5 * 3600  # a local model needs 20-30 min to explore and write one test


def _run_timeout(values: dict[str, Any]) -> int:
    return OLLAMA_RUN_TIMEOUT_S if values.get("llm_provider") == "ollama" else RUN_TIMEOUT_S


class ServerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SERVER_",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    # postgresql+psycopg://…; the API and the worker each have their own role, neither owns
    # the tables, so row-level security always applies to them.
    database_url: SecretStr
    web_origin: str = "http://localhost:8080"  # where the browser finds the app

    # Login (H11): any OpenID Connect provider. issuer = as the browser sees it.
    oidc_issuer: str = "http://localhost:8081/realms/agentic-qa"
    oidc_jwks_url: str = "http://keycloak:8080/realms/agentic-qa/protocol/openid-connect/certs"
    oidc_audience: str = "agentic-qa-api"
    oidc_client_id: str = "agentic-qa-web"

    # AWS (LocalStack here)
    aws_region: str = "us-east-1"
    aws_endpoint_url: str | None = None  # None = real AWS
    aws_public_endpoint_url: str | None = None  # in upload links: what the browser can reach
    bucket: str = "agentic-qa"
    runs_queue: str = "agentic-qa-runs"
    ingest_queue: str = "agentic-qa-ingest"
    kms_key: str = "alias/agentic-qa"

    # The model every run uses. The claude CLI is refused: it is a personal login (H12).
    llm_provider: Provider = "ollama"
    chat_model: str = "qwen2.5:14b-instruct"
    # The model that writes the tests (the worker of build_write_graph); unset: the one above.
    # Both or neither, and only with llm_provider=ollama: otherwise that subgraph is not used.
    write_llm_provider: Provider | None = None
    write_chat_model: str = ""
    # true: a flat test first, its page objects by code (agentic_qa.agents.flat_writer). Only used
    # with llm_provider=ollama, as the subgraph it belongs to
    flat_tests: bool = False
    # Explore each test case on its own, with the coverage check. Always on with Ollama
    explore_subgraph: bool = False
    # Test cases explored at the same time; only for the demo app, where each has its own copy
    explore_workers: int = Field(default=1, ge=1, le=4)
    ollama_base_url: str = "http://host.docker.internal:11434"
    # room for the write prompt, <repo_profile>, a refused answer and a retry (f3280777 hit 17k)
    ollama_num_ctx: int = 32_768
    ollama_num_predict: int = 4_000
    # page objects and a test are long; an answer was cut off at 6000 (SHOP-15, 2026-12-25)
    ollama_write_num_predict: int = 10_000
    # a plan for 6 test cases, thinking included, was cut off at 4000 (SHOP-15, 2026-12-26)
    ollama_plan_num_predict: int = 8_000
    request_timeout_s: float = 600.0
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    bedrock_region: str = "ap-south-1"  # only used with llm_provider=bedrock
    price_input_per_mtok: float = Field(default=0.0, ge=0)
    price_output_per_mtok: float = Field(default=0.0, ge=0)
    # Input a provider keeps between calls (Claude). None = the input's price
    price_cache_read_per_mtok: float | None = Field(default=None, ge=0)
    price_cache_write_per_mtok: float | None = Field(default=None, ge=0)
    embedding_model: str = "nomic-embed-text"
    chroma_host: str = "chroma"  # the platform's own Chroma: one database per workspace
    chroma_port: int = 8000

    # Where generated code runs
    launcher_url: str = "http://launcher:8090"
    launcher_token: SecretStr = SecretStr("")
    # On AWS there is no launcher: each job is an ECS task (isolation/fargate.py). Set by Terraform
    runner_cluster: str = ""  # empty: the launcher above
    runner_task: str = ""  # the task definition, with its revision
    runner_subnets: str = ""  # without a route to the internet; comma-separated
    runner_security_group: str = ""
    egress_service: str = "egress"

    # Private hosts customers' connections may use although they are private, "host:port":
    # only for a local stack (the sample app). Empty in production.
    allowed_private_hosts: str = ""
    require_domain_proof: bool = True  # a customer proves control of a target domain first

    # GitHub App (H9). Unset: only public repositories, read-only, and no pull requests.
    github_app_id: str = ""
    github_app_slug: str = ""
    github_client_id: str = ""
    github_client_secret: SecretStr = SecretStr("")
    github_private_key: SecretStr = SecretStr("")
    # Customers without a repository copy this one into their own GitHub account, on GitHub's
    # page. It must be a public template repository.
    sample_repository: str = Field(
        default="adarsha89/sample-playwright-test-automation",
        pattern=r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$",
    )
    state_secret: SecretStr = SecretStr("")  # signs the install link's `state`

    # Email to reviewers when a run waits for them. Unset host: only the in-app notice.
    smtp_host: str = ""
    smtp_port: int = 25
    mail_from: str = "agentic-qa@localhost"

    # Of work, not of waiting for a person: it starts again after every answer. Unset: 5 hours
    # with Ollama, else 1 hour.
    run_timeout_s: int = Field(default_factory=_run_timeout)
    # most test cases in the plan of one run: when it does not say, and the most it may ask for
    default_scenarios: int = Field(default=DEFAULT_PLAN_SCENARIOS, ge=1, le=MAX_PLAN_SCENARIOS)
    max_scenarios: int = Field(default=MAX_PLAN_SCENARIOS, ge=1, le=MAX_PLAN_SCENARIOS)
    # false: no worker runs (the website alone). The API then refuses what only a worker can do,
    # instead of letting it wait for ever
    worker_available: bool = True
    lease_s: int = 90
    worker_concurrency: int = Field(default=1, ge=1, le=16)
    max_attempts: int = 3  # a run whose worker keeps dying is failed, not retried for ever

    # Langfuse tracing: ONE switch for the whole app. On: every run of every organisation is
    # traced (stories, prompts and page snapshots, with secrets masked). Off: none is.
    tracing_enabled: bool = False
    tracing_environment: str = Field(default="hosted-local", pattern=r"^[a-z0-9_-]{1,40}$")
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "http://host.docker.internal:3000"  # a Langfuse on this laptop

    @model_validator(mode="after")
    def _tracing_needs_keys(self) -> Self:
        if self.tracing_enabled and not (self.langfuse_public_key and self.langfuse_secret_key):
            raise ValueError(
                "SERVER_TRACING_ENABLED=true needs SERVER_LANGFUSE_PUBLIC_KEY and "
                "SERVER_LANGFUSE_SECRET_KEY"
            )
        return self

    @model_validator(mode="after")
    def _write_model_is_complete_and_used(self) -> Self:
        """At start-up, not in the middle of a customer's run. Its API key is checked per run:
        only the worker has it."""
        if (self.write_llm_provider is None) != (not self.write_chat_model):
            raise ValueError(
                "set both SERVER_WRITE_LLM_PROVIDER and SERVER_WRITE_CHAT_MODEL, or neither"
            )
        if self.write_llm_provider is not None and self.llm_provider != "ollama":
            raise ValueError("SERVER_WRITE_LLM_PROVIDER needs SERVER_LLM_PROVIDER=ollama")
        return self

    @property
    def explores_per_scenario(self) -> bool:
        """The explorer that reads the app map."""
        return self.llm_provider == "ollama" or self.explore_subgraph

    @property
    def private_hosts(self) -> frozenset[str]:
        return frozenset(h.strip() for h in self.allowed_private_hosts.split(",") if h.strip())

    @property
    def github_configured(self) -> bool:
        return bool(self.github_app_id and self.github_private_key.get_secret_value())


@lru_cache
def get_settings() -> ServerSettings:
    return ServerSettings()
