"""Short jobs: index knowledge, test a connection, delete an organisation's leftovers."""

import asyncio
import hashlib
import logging
import tempfile
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from langchain_core.documents import Document
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy import delete, func, select, update

from agentic_qa.automation_repo.checkout import CheckoutError, resolve_branch
from agentic_qa.knowledge.chroma import embeddings_for
from agentic_qa.knowledge.ingest import ACCESS, KnowledgeFile, indexed, plan, sync
from agentic_qa_server.aws import Aws, prefix
from agentic_qa_server.connections.github import GitHub, GitHubError
from agentic_qa_server.connections.knowledge import drop_uploads, open_customer, open_uploads
from agentic_qa_server.connections.network import ConnectionProblem, check_host
from agentic_qa_server.db.models import Org, Run, Upload, Workspace, now
from agentic_qa_server.schemas import UPLOAD_LIMITS, WorkspaceConfig
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker import parse
from agentic_qa_server.worker.config import engine_config
from agentic_qa_server.worker.store import Store

log = logging.getLogger("worker")


class Tasks:
    def __init__(
        self,
        settings: ServerSettings,
        store: Store,
        aws: Aws,
        checkpointer: BaseCheckpointSaver[Any],
        github: GitHub | None = None,
    ) -> None:
        self.settings, self.store, self.aws = settings, store, aws
        self.checkpointer = checkpointer
        self.github = github or GitHub(settings)

    async def handle(self, message: dict[str, Any]) -> None:
        org = uuid.UUID(message["org"])
        match message["kind"]:
            case "ingest":
                await self.ingest(org, uuid.UUID(message["workspace"]))
            case "check":
                await self.check(org, message)
            case "purge":
                await self.purge(org, message)

    # ---- knowledge -------------------------------------------------------------------------

    async def _mark(self, org: uuid.UUID, upload: uuid.UUID, **values: Any) -> None:
        async with self.store.db.tenant(org) as s:
            # a file someone deleted meanwhile stays "deleting"
            await s.execute(
                update(Upload)
                .where(Upload.id == upload, Upload.status != "deleting")
                .values(**values)
            )

    async def ingest(self, org: uuid.UUID, workspace: uuid.UUID) -> None:
        """Make the index hold exactly the workspace's files. Running it twice changes nothing;
        a session lock keeps two workers from syncing one index at the same time."""
        async with self.store.db.engine.connect() as lock:
            await lock.execute(select(func.pg_advisory_lock(workspace.int % 2**63)))
            try:
                await self._ingest(org, workspace)
            finally:
                await lock.execute(select(func.pg_advisory_unlock(workspace.int % 2**63)))

    async def _ingest(self, org: uuid.UUID, workspace: uuid.UUID) -> None:
        async with self.store.db.tenant(org) as s:
            rows = list(
                await s.scalars(
                    select(Upload).where(
                        Upload.workspace_id == workspace,
                        Upload.purpose == "knowledge",
                        Upload.status != "new",
                    )
                )
            )
        if not rows:
            return
        collection = await asyncio.to_thread(open_uploads, self.settings, workspace)
        config = engine_config(self.settings, WorkspaceConfig(), {}, run_id=uuid.uuid4())
        embeddings = embeddings_for(self.settings.embedding_model, config)
        keep = [u for u in rows if u.status != "deleting"]
        known = await asyncio.to_thread(indexed, collection)
        # what is gone leaves the index first, whatever happens to the other files
        ids = {self._doc_id(u) for u in keep}
        for doc_id, (_, chunk_ids) in known.items():
            if doc_id not in ids:
                await asyncio.to_thread(collection.delete, ids=chunk_ids)
        for u in (u for u in rows if u.status == "deleting"):
            await self.aws.delete_prefix(u.key)
            async with self.store.db.tenant(org) as s:
                await s.execute(delete(Upload).where(Upload.id == u.id))
        for u in keep:  # one by one: a broken file doesn't stop the others
            if u.status == "ready" and self._doc_id(u) in known:
                continue
            await self._mark(org, u.id, status="indexing", error="")
            try:
                chunks = await self._index(u, collection, embeddings)
            except (parse.ParseError, ValueError) as exc:
                await self._mark(org, u.id, status="failed", error=str(exc)[:300])
            except Exception as exc:
                log.error("ingest %s: %s", u.id, type(exc).__name__, exc_info=True)
                text = "indexing failed on our side: it is tried again when you add a file"
                await self._mark(org, u.id, status="failed", error=text)
            else:
                await self._mark(org, u.id, status="ready", error="", chunks=chunks)

    @staticmethod
    def _doc_id(upload: Upload) -> str:
        return upload.key.rsplit("/", 1)[-1]

    async def _index(self, upload: Upload, collection: Any, embeddings: Any) -> int:
        data = await self.aws.get(upload.key, UPLOAD_LIMITS["knowledge"][1])
        doc_id = self._doc_id(upload)
        digest = hashlib.sha256(data).hexdigest()

        def work() -> int:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / doc_id
                path.write_bytes(data)
                parsed = parse.parse_file(path)
                file = KnowledgeFile(path, doc_id, digest, upload.created_at)
                documents = [
                    Document(
                        d.text,
                        metadata={
                            **d.metadata,
                            "title": Path(upload.name).stem.replace("_", " "),
                            "doc_id": doc_id,
                            "source_id": upload.name,  # what reports and prompts name
                            "content_hash": digest,
                            "access": ACCESS,
                            "updated_at": upload.created_at.isoformat(),
                            "updated_ts": int(upload.created_at.timestamp()),
                        },
                    )
                    for d in parsed
                ]
                mine = {k: v for k, v in indexed(collection).items() if k == doc_id}
                if not plan([file], mine).to_index:
                    return len(mine[doc_id][1])
                return sync([file], collection, embeddings, {doc_id: documents}, only=True).chunks

        return await asyncio.to_thread(work)

    # ---- connection tests ---------------------------------------------------------------------

    async def check(self, org: uuid.UUID, message: dict[str, Any]) -> None:
        workspace_id, connection = uuid.UUID(message["workspace"]), message["connection"]
        async with self.store.db.tenant(org) as s:
            w = await s.get(Workspace, workspace_id)
        if w is None or w.version != message["version"]:
            return  # changed since: the person tests the new settings
        config = WorkspaceConfig.model_validate(w.config)
        secrets = await self.store.secrets(org, workspace_id)
        try:
            text = await asyncio.to_thread(self.test, connection, config, secrets, w.proof_token)
            result = {"status": "ok", "message": text}
        except (ConnectionProblem, GitHubError, CheckoutError) as exc:
            result = {"status": "failed", "message": str(exc)[:500]}
        except Exception as exc:
            log.warning("check %s: %s", connection, type(exc).__name__, exc_info=True)
            result = {"status": "failed", "message": "the test failed on our side: try again"}
        result["at"] = now().isoformat()
        async with self.store.db.tenant(org) as s:
            current = await s.get(Workspace, workspace_id, with_for_update=True)
            if current is not None and current.version == message["version"]:
                current.checks = {**current.checks, connection: result}

    def test(
        self, connection: str, config: WorkspaceConfig, secrets: dict[str, str], proof: str
    ) -> str:
        """What works, in one sentence. Raises with what is wrong and what to do."""
        if connection == "target":
            return self._target(config, secrets, proof)
        if connection.startswith("chroma."):
            return self._chroma(connection, config, secrets)
        if connection == "repository":
            return self._repository(config)
        return self._atlassian(connection, config, secrets)

    def _target(self, config: WorkspaceConfig, secrets: dict[str, str], proof: str) -> str:
        t = config.target
        if t.kind == "demo":
            return "The demo shop starts for each run: nothing to connect."
        for url in (t.base_url, *t.allowed_origins):
            parts = httpx.URL(url)
            port = parts.port or (443 if parts.scheme == "https" else 80)
            check_host(parts.host, port, self.settings.private_hosts)
        if missing := [u.name for u in t.users if f"target.{u.name}" not in secrets]:
            raise ConnectionProblem(f"enter the password of the test user {', '.join(missing)}")
        with httpx.Client(timeout=15, follow_redirects=False) as client:  # through the proxy
            try:
                page = client.get(f"{t.base_url}{t.start_path}")
            except httpx.HTTPError as exc:
                raise ConnectionProblem(
                    f"{t.base_url} does not answer ({type(exc).__name__}): is it running and "
                    "reachable from the internet?"
                ) from exc
            if page.status_code >= 400:
                raise ConnectionProblem(
                    f"{t.start_path} answers with HTTP {page.status_code}: check the start page"
                )
            if self.settings.require_domain_proof:
                path = "/.well-known/agentic-qa.txt"
                try:
                    found = client.get(f"{t.base_url}{path}")
                    ok = found.status_code == 200 and found.text.strip() == proof
                except httpx.HTTPError:
                    ok = False
                if not ok:
                    raise ConnectionProblem(
                        f"show that this site is yours: publish a file at {path} that holds only "
                        f"{proof}"
                    )
        return f"{t.name} answers, and {len(t.users)} test users are set."

    def _chroma(self, connection: str, config: WorkspaceConfig, secrets: dict[str, str]) -> str:
        server = next((c for c in config.chroma if f"chroma.{c.name}" == connection), None)
        if server is None:
            raise ConnectionProblem("this knowledge server no longer exists")
        if not server.ssl and f"{server.host}:{server.port}" not in self.settings.private_hosts:
            raise ConnectionProblem("turn on TLS: the token would travel unencrypted")
        engine = engine_config(self.settings, config, secrets, run_id=uuid.uuid4())
        try:
            opened = open_customer(server, secrets.get(connection), engine, self.settings)
        except ConnectionProblem:
            raise
        except Exception as exc:
            raise ConnectionProblem(chroma_problem(server.name, exc)) from exc
        total = opened.collection.count()
        if total == 0:
            raise ConnectionProblem(f"the collection {server.collection} is empty")
        recorded = (opened.collection.metadata or {}).get("embedding")
        size = len(opened.embed("test"))
        sample = opened.collection.get(limit=1, include=["embeddings"])["embeddings"]
        if len(sample[0]) != size:
            raise ConnectionProblem(
                f"the collection's vectors have {len(sample[0])} numbers, but "
                f"{server.embedding_model} makes {size}: choose the model that built it"
            )
        labelled = opened.collection.get(
            where={"access": {"$in": ["public", "internal", "restricted"]}}, limit=1, include=[]
        )["ids"]
        if not labelled and not server.unlabelled_is_internal:
            raise ConnectionProblem(
                "its chunks have no `access` metadata, so no run would find anything. If every "
                "chunk may be used, turn on “Treat unlabelled chunks as internal”."
            )
        note = "" if recorded else " It does not record its embedding model: make sure it is right."
        return f"Connected: {total} chunks in {server.collection}.{note}"

    def _repository(self, config: WorkspaceConfig) -> str:
        repository = config.repository
        if repository is None:
            raise ConnectionProblem("choose a repository first")
        token = self.github.token_for(repository)
        try:
            commit = resolve_branch(repository.url, repository.branch, token)
        except CheckoutError as exc:
            hint = "" if token else " A private repository needs the GitHub App."
            raise ConnectionProblem(
                f"{repository.full_name}, branch {repository.branch}: can't be read.{hint}"
            ) from exc
        rights = "pull requests can be opened" if token else "read only: no pull requests"
        return f"{repository.branch} is at {commit[:12]}; {rights}."

    def _atlassian(self, kind: str, config: WorkspaceConfig, secrets: dict[str, str]) -> str:
        site = config.jira if kind == "jira" else config.confluence
        if site is None:
            raise ConnectionProblem("fill in this connection first")
        if kind not in secrets:
            raise ConnectionProblem("enter the API token")
        if config.jira and kind == "jira":
            paths = {config.jira.project: f"/rest/api/3/project/{config.jira.project}"}
        else:
            spaces = config.confluence.spaces if config.confluence else ()
            # v2: Confluence Cloud answers 410 (removed) to /wiki/rest/api/space
            paths = {s: f"/wiki/api/v2/spaces?keys={quote(s, safe='')}" for s in spaces}
        host = httpx.URL(site.url).host
        with httpx.Client(auth=(site.email, secrets[kind]), timeout=15) as client:
            for name, path in paths.items():
                try:
                    answer = client.get(f"{site.url}{path}")
                except httpx.HTTPError as exc:
                    raise ConnectionProblem(f"{host} does not answer") from exc
                status = answer.status_code
                if status == 200 and kind == "confluence" and not _has_space(answer, name):
                    status = 404  # v2 gives an empty list for a space that is not there
                if status == 401:
                    raise ConnectionProblem("the email or the API token is wrong")
                if status in (403, 404):
                    raise ConnectionProblem(f"{name} was not found, or this account can't see it")
                if status != 200:
                    raise ConnectionProblem(f"{host} answered with HTTP {status}")
        return f"Connected to {', '.join(paths)} on {host}."

    # ---- deletion -------------------------------------------------------------------------------

    async def purge(self, org: uuid.UUID, message: dict[str, Any]) -> None:
        for workspace in message["workspaces"]:
            await asyncio.to_thread(drop_uploads, self.settings, uuid.UUID(workspace))
            await self.aws.delete_prefix(prefix(org, uuid.UUID(workspace)))
        for run in message["runs"]:
            await self.checkpointer.adelete_thread(uuid.UUID(run).hex)

    async def expire(self, org: uuid.UUID) -> None:
        """Files and saved state of runs older than the organisation's retention time."""
        async with self.store.db.tenant(org) as s:
            settings = await s.get(Org, org)
            if settings is None:
                return
            limit = now() - timedelta(days=settings.retention_days)
            old = list(await s.scalars(select(Run).where(Run.finished_at < limit).limit(50)))
        for run in old:
            await self.aws.delete_prefix(f"{prefix(org, run.workspace_id)}runs/{run.id}/")
            for upload in run.request.get("uploads", []):
                await self.aws.delete_prefix(f"{prefix(org, run.workspace_id)}story/{upload}")
            await self.checkpointer.adelete_thread(run.id.hex)
            async with self.store.db.tenant(org) as s:
                await s.execute(delete(Run).where(Run.id == run.id))


def _has_space(answer: httpx.Response, key: str) -> bool:
    try:
        return any(space["key"] == key for space in answer.json()["results"])
    except (ValueError, KeyError, TypeError):
        return False


def chroma_problem(name: str, exc: Exception) -> str:
    text = str(exc)
    low = text.lower()
    if any(w in low for w in ("401", "403", "unauthorized", "forbidden", "authenticat")):
        return f"{name}: the token was refused: check it, and the header it is sent in"
    if "no collection" in low:
        return f"{name}: the collection was not found in this tenant and database"
    if "was built with" in low:
        return f"{name}: the collection was built with another embedding model"
    return f"{name}: the server can't be reached: check the host, the port and TLS"
