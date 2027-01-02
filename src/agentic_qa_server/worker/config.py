"""A run's EngineConfig, from the settings it started with (H4) and secrets decrypted now."""

import json
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import HttpUrl, SecretStr

from agentic_qa.engine.config import PROJECT_ROOT, SANDBOX_ROOT, EngineConfig, TargetUser
from agentic_qa_server.schemas import WorkspaceConfig
from agentic_qa_server.settings import ServerSettings

# The demo app, as EngineConfig fields. The sample repository was written for it: its
# config/env.ts reads the variables of `repo_test_env`.
DEMO_FILE = PROJECT_ROOT / "target_app" / "target.json"
EXPLORE_MEMORY = "explore-memory.json"  # what exploring learnt about the workspace's app


def work_root(run_id: uuid.UUID) -> Path:
    return SANDBOX_ROOT / "work" / run_id.hex


def demo_target() -> dict[str, Any]:
    values: dict[str, Any] = json.loads(DEMO_FILE.read_text(encoding="utf-8"))
    return values


def repo_env(workspace: WorkspaceConfig) -> dict[str, str]:
    """The variables of the repository's tests. A copy of the sample needs its two, or its
    config does not load: they get the first test user, unless the customer set them."""
    given = workspace.target.repo_env
    if workspace.repository is None or not workspace.repository.from_sample:
        return given
    users = workspace.target.users
    name = users[0].name if users else ""
    sample = {
        variable: re.sub(r":\w+(?=\}\})", f":{name}", value) if name else "none"
        for variable, value in demo_target()["repo_test_env"].items()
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
        "explore_subgraph": settings.explores_per_scenario,
        # an external app is shared, and nothing says which of its users can stand in for the
        # first one. The demo app: no more than its parallel users (EngineConfig.explore_at_once)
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
        "bedrock_region": settings.bedrock_region,
        "price_input_per_mtok": settings.price_input_per_mtok,
        "price_output_per_mtok": settings.price_output_per_mtok,
        "price_cache_read_per_mtok": settings.price_cache_read_per_mtok,
        "price_cache_write_per_mtok": settings.price_cache_write_per_mtok,
        "knowledge_embedding_model": settings.embedding_model,
        "target_app_name": t.name,
        "target_app_description": t.description,
        "target_start_path": t.start_path,
        # the customer's own map; for the demo app it replaces the one in DEMO_FILE
        "target_map": workspace.app_map.text if workspace.app_map else "",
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
        values |= {**demo_target(), "target_ui_variant": t.demo_variant}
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
