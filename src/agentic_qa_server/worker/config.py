"""A run's EngineConfig, from the settings it started with (H4) and secrets decrypted now."""

import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import HttpUrl, SecretStr

from agentic_qa.engine.config import E2E_DEMO_PASSWORD, SANDBOX_ROOT, EngineConfig, TargetUser
from agentic_qa_server.schemas import WorkspaceConfig
from agentic_qa_server.settings import ServerSettings

# What the sample repository's config/env.ts reads (it was written for the demo shop)
SAMPLE_USERNAME, SAMPLE_PASSWORD = "SHOPFLOW_USERNAME", "SHOPFLOW_PASSWORD"
EXPLORE_MEMORY = "explore-memory.json"  # what exploring learnt about the workspace's app
DEMO_PORT = 8000  # of ShopFlow inside the runner that explores it


def work_root(run_id: uuid.UUID) -> Path:
    return SANDBOX_ROOT / "work" / run_id.hex


def repo_env(workspace: WorkspaceConfig) -> dict[str, str]:
    """The variables of the repository's tests. A copy of the sample needs its two, or its
    config does not load: they get the first test user, unless the customer set them."""
    given = workspace.target.repo_env
    if workspace.repository is None or not workspace.repository.from_sample:
        return given
    users = workspace.target.users
    name = users[0].name if users else ""
    sample = {
        SAMPLE_USERNAME: f"{{{{user:{name}}}}}" if name else "none",
        SAMPLE_PASSWORD: f"{{{{secret:{name}}}}}" if name else "none",
    }
    return {**sample, **given}


def engine_config(
    settings: ServerSettings,
    workspace: WorkspaceConfig,
    secrets: Mapping[str, str],
    *,
    run_id: uuid.UUID,
    branch_commit: str | None = None,
    repository_token: str | None = None,
    max_scenarios: int | None = None,
) -> EngineConfig:
    """Only named values are passed on. EngineConfig reads no environment, so a server variable
    can't end up in a customer's run."""
    t = workspace.target
    values: dict[str, Any] = {
        "llm_provider": settings.llm_provider,
        "chat_model": settings.chat_model,
        "write_llm_provider": settings.write_llm_provider,
        "write_chat_model": settings.write_chat_model,
        "explore_subgraph": settings.llm_provider == "ollama" or settings.explore_subgraph,
        # an external app is shared: test cases with the same user would change each other's cart
        "explore_workers": 1 if t.kind == "external" else settings.explore_workers,
        "flat_tests": settings.flat_tests,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_num_ctx": settings.ollama_num_ctx,
        "ollama_num_predict": settings.ollama_num_predict,
        "ollama_write_num_predict": settings.ollama_write_num_predict,
        "ollama_plan_num_predict": settings.ollama_plan_num_predict,
        "request_timeout_s": settings.request_timeout_s,
        "anthropic_api_key": settings.anthropic_api_key,
        "openai_api_key": settings.openai_api_key,
        "price_input_per_mtok": settings.price_input_per_mtok,
        "price_output_per_mtok": settings.price_output_per_mtok,
        "knowledge_embedding_model": settings.embedding_model,
        "target_app_name": t.name,
        "target_app_description": t.description,
        "target_start_path": t.start_path,
        "capture_snapshots": True,  # self-healing of later runs needs them
        # never over the server's limit, which may be lower than its default
        "max_scenarios": min(max_scenarios or settings.default_scenarios, settings.max_scenarios),
        "max_heal_rounds": workspace.max_heal_rounds,
        "max_clarification_rounds": workspace.max_clarification_rounds,
        "atlassian_server": "mcp-atlassian",  # installed in the image, never downloaded
        "jira_project_only": True,
    }
    if t.kind == "external":
        values |= {
            "target_kind": "external",
            "target_base_url": HttpUrl(t.base_url),
            "target_allowed_origins": t.allowed_origins,
            "target_users": tuple(
                TargetUser(
                    name=u.name,
                    username=u.username,
                    password=SecretStr(secrets.get(f"target.{u.name}", "")),
                )
                for u in t.users
            ),
            "repo_test_env": repo_env(workspace),
        }
    else:
        values |= {
            "target_base_url": HttpUrl(f"http://127.0.0.1:{DEMO_PORT}"),
            "demo_password": SecretStr(E2E_DEMO_PASSWORD),
            "target_ui_variant": t.demo_variant,
        }
    if workspace.jira and "jira" in secrets:
        values |= {
            "jira_url": HttpUrl(workspace.jira.url),
            "jira_email": workspace.jira.email,
            "jira_api_token": SecretStr(secrets["jira"]),
            "jira_project": workspace.jira.project,
        }
    if workspace.confluence and "confluence" in secrets:
        values |= {
            "confluence_url": HttpUrl(f"{workspace.confluence.url}/wiki"),
            "confluence_email": workspace.confluence.email,
            "confluence_api_token": SecretStr(secrets["confluence"]),
            "confluence_spaces": ",".join(workspace.confluence.spaces),
        }
    if workspace.repository and branch_commit:
        values |= {
            "automation_repo_url": workspace.repository.url,
            "automation_repo_commit": branch_commit,
            "automation_repo_allowed_prefixes": workspace.repository.url,
            "automation_repo_token": SecretStr(repository_token) if repository_token else None,
            "repo_project": workspace.repository.project,
        }
    if settings.llm_provider == "ollama":
        values["explore_memory_file"] = work_root(run_id) / EXPLORE_MEMORY
    return EngineConfig.model_validate(values).in_work_dir(work_root(run_id))
