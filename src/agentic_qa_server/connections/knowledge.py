"""A workspace's knowledge: its own uploads (the platform's Chroma, one database per
workspace) and the customer's Chroma servers, merged by rank."""

import uuid
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError, NotFoundError

from agentic_qa.engine.config import EngineConfig
from agentic_qa.knowledge import NoRetriever, Retriever
from agentic_qa.knowledge.chroma import ChromaRetriever, MultiRetriever, SourceConfig, embedding_id
from agentic_qa_server.connections.network import check_host
from agentic_qa_server.schemas import ChromaServer, WorkspaceConfig
from agentic_qa_server.settings import ServerSettings

UPLOADS = "uploads"


def database_of(workspace_id: uuid.UUID) -> str:
    return f"ws_{workspace_id.hex}"


def uploads_source(settings: ServerSettings, workspace_id: uuid.UUID) -> SourceConfig:
    return SourceConfig(
        name=UPLOADS,
        collection=UPLOADS,
        host=settings.chroma_host,
        port=settings.chroma_port,
        database=database_of(workspace_id),
        embedding_model=settings.embedding_model,
    )


def open_uploads(settings: ServerSettings, workspace_id: uuid.UUID) -> Any:
    """The workspace's collection; created with its database the first time."""
    at = {"host": settings.chroma_host, "port": settings.chroma_port}
    quiet = ChromaSettings(anonymized_telemetry=False)
    name = database_of(workspace_id)
    admin = chromadb.AdminClient(
        ChromaSettings(
            chroma_api_impl="chromadb.api.fastapi.FastAPI",
            chroma_server_host=settings.chroma_host,
            chroma_server_http_port=settings.chroma_port,
            anonymized_telemetry=False,
        )
    )
    try:
        admin.get_database(name)
    except (NotFoundError, ChromaError, ValueError):
        admin.create_database(name)
    client = chromadb.HttpClient(**at, database=name, settings=quiet)  # type: ignore[arg-type]
    metadata = {"embedding": embedding_id(settings.embedding_model)}
    return client.get_or_create_collection(UPLOADS, metadata=metadata)


def drop_uploads(settings: ServerSettings, workspace_id: uuid.UUID) -> None:
    admin = chromadb.AdminClient(
        ChromaSettings(
            chroma_api_impl="chromadb.api.fastapi.FastAPI",
            chroma_server_host=settings.chroma_host,
            chroma_server_http_port=settings.chroma_port,
            anonymized_telemetry=False,
        )
    )
    with suppress(NotFoundError, ValueError):
        admin.delete_database(database_of(workspace_id))


def customer_source(server: ChromaServer, token: str | None) -> SourceConfig:
    headers = {}
    if token:
        bearer = server.token_header == "Authorization"  # noqa: S105 (a header's name)
        headers = {server.token_header: f"Bearer {token}" if bearer else token}
    return SourceConfig(
        name=server.name,
        collection=server.collection,
        host=server.host,
        port=server.port,
        ssl=server.ssl,
        headers=headers,
        tenant=server.tenant,
        database=server.database,
        embedding_model=server.embedding_model,
        unlabelled_is_internal=server.unlabelled_is_internal,
    )


def open_customer(
    server: ChromaServer, token: str | None, config: EngineConfig, settings: ServerSettings
) -> ChromaRetriever:
    check_host(server.host, server.port, settings.private_hosts)
    # expand_env=False: "${ANTHROPIC_API_KEY}" typed by a customer is sent as these characters
    return ChromaRetriever.connect(customer_source(server, token), config, expand_env=False)


def open_all(
    workspace: WorkspaceConfig,
    workspace_id: uuid.UUID,
    has_uploads: bool,
    secrets: Mapping[str, str],
    config: EngineConfig,
    settings: ServerSettings,
) -> Retriever:
    found: list[ChromaRetriever] = []
    if has_uploads:
        found.append(ChromaRetriever.connect(uploads_source(settings, workspace_id), config))
    for server in workspace.chroma:
        token = secrets.get(f"chroma.{server.name}")
        found.append(open_customer(server, token, config, settings))
    return MultiRetriever(tuple(found)) if found else NoRetriever()
