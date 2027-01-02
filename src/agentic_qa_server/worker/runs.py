"""Do one run until it needs a person or ends."""

import asyncio
import logging
import shutil
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import ValidationError

from agentic_qa.agents.repo_analysis import RepoAnalysisError
from agentic_qa.automation.writer import run_dir
from agentic_qa.automation_repo.checkout import CheckoutError, resolve_branch
from agentic_qa.automation_repo.suite import repo_run_dir
from agentic_qa.engine.compose import EngineDeps, EngineError, RunRequest, compose
from agentic_qa.engine.config import EngineConfig
from agentic_qa.engine.inputs import prepare_repo_suite
from agentic_qa.engine.service import Outcome, RunService
from agentic_qa.execution.runner import HTML_REPORT
from agentic_qa.integrations.sources import SourceText, make_source
from agentic_qa.reporting.outcome import (
    RUN_REPORT_HTML,
    finished_answers,
    stopped_answers,
    write_run_report,
)
from agentic_qa.reporting.report import write_report
from agentic_qa.state import WorkflowState
from agentic_qa_server.aws import Aws
from agentic_qa_server.connections.github import GitHub, GitHubError
from agentic_qa_server.connections.knowledge import open_all
from agentic_qa_server.connections.publish import make_publish
from agentic_qa_server.db.models import Run, now
from agentic_qa_server.isolation.fargate import runner_for
from agentic_qa_server.isolation.runner import IsolatedRunner, RunnerError
from agentic_qa_server.schemas import UPLOAD_LIMITS, NewRun, WorkspaceConfig
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker import parse
from agentic_qa_server.worker.bundle import zip_of_tests
from agentic_qa_server.worker.config import engine_config, work_root
from agentic_qa_server.worker.files import WorkFolder
from agentic_qa_server.worker.html_report import secrets_of, shareable_report
from agentic_qa_server.worker.mail import tell_reviewers
from agentic_qa_server.worker.review import (
    content_hash,
    final_status,
    question_id,
    results,
    review,
)
from agentic_qa_server.worker.store import Store, Used, usage_of
from agentic_qa_server.worker.tracing import WorkerTracer

log = logging.getLogger("worker")
TIME_LIMIT = "time limit reached"


class RunProblem(RuntimeError):
    """The run can't go on. The message says what failed and what to do."""


class BudgetUsedUp(RunProblem):
    pass


class Meter(BaseCallbackHandler):
    """Counts tokens and stops the run BEFORE a model call the budget no longer covers."""

    raise_error = True  # else LangChain only logs what a callback raises
    run_inline = True

    def __init__(self, left: int) -> None:
        self.left = left
        self.new: Used = (0, 0, 0, 0)  # not yet written to the database
        self.stopped = False

    def _check(self, *_: Any, **__: Any) -> None:
        if self.stopped:
            raise RunProblem("cancelled")
        if self.left <= 0:
            raise BudgetUsedUp(
                "This month's token budget is used up. An admin can raise it in Settings."
            )

    on_chat_model_start = _check
    on_llm_start = _check

    def on_llm_end(self, response: LLMResult, **_: Any) -> None:
        for batch in response.generations:
            for generation in batch:
                usage = usage_of(
                    getattr(getattr(generation, "message", None), "usage_metadata", None)
                )
                read, written = self.new[2] + usage[2], self.new[3] + usage[3]
                self.new = (self.new[0] + usage[0], self.new[1] + usage[1], read, written)
                self.left -= usage[0] + usage[1]  # cached tokens are part of the input

    def take(self) -> Used:
        used, self.new = self.new, (0, 0, 0, 0)
        return used


def same_thread(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


class RunWorker:
    def __init__(
        self,
        settings: ServerSettings,
        store: Store,
        aws: Aws,
        checkpointer: BaseCheckpointSaver[Any],
        *,
        base_deps: EngineDeps | None = None,
        github: GitHub | None = None,
        tracer: WorkerTracer | None = None,
    ) -> None:
        self.settings, self.store, self.aws = settings, store, aws
        self.checkpointer = checkpointer
        self._base = base_deps
        self.github = github or GitHub(settings)
        self.tracer = tracer or WorkerTracer.off()  # one for the process: see worker/tracing.py

    async def handle(self, org: uuid.UUID, run_id: uuid.UUID) -> bool:
        """False: the run is busy, look at this message again later."""
        claim = await self.store.claim(org, run_id)
        if claim.run is None:
            return not claim.busy
        run = claim.run
        meter = Meter(await self.store.budget_left(org))
        runner = runner_for(self.settings, run_id.hex)
        work = asyncio.create_task(self._work(run, meter, runner))
        beat = asyncio.create_task(self._beat(run, meter))
        try:
            await asyncio.wait({work, beat}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():  # cancelled, or the lease is lost
                meter.stopped = True
                await asyncio.to_thread(runner.cancel)  # ends the blocking call, too
                work.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await work
                ended = beat.done() and not beat.cancelled() and beat.exception() is None
                why = beat.result() if ended else ""
                await self._end(run, meter, "cancelled", "", why=why)
                return True
            await work
        except (EngineError, RunProblem, RunnerError, GitHubError, parse.ParseError) as exc:
            await self._end(run, meter, "failed", str(exc))
        except Exception as exc:
            # the customer gets a plain sentence; the log gets the type, never the content
            log.error("run %s org %s failed: %s", run_id, org, type(exc).__name__, exc_info=True)
            await self._end(run, meter, "failed", _plain(exc), extra=_evidence(exc))
        finally:
            beat.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await beat
        return True

    async def _beat(self, run: Run, meter: Meter) -> str:
        """Returns why the run must stop: TIME_LIMIT, or "" (cancelled, or no longer ours)."""
        deadline = asyncio.get_running_loop().time() + self.settings.run_timeout_s
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(3)
            if not await self.store.beat(run.org_id, run.id, meter.take()):
                return ""
        await self.store.event(run.org_id, run.id, "stopped", TIME_LIMIT)
        return TIME_LIMIT

    async def _end(
        self,
        run: Run,
        meter: Meter,
        status: str,
        error: str,
        why: str = "",
        extra: Sequence[tuple[str, str, str]] = (),
    ) -> None:
        """extra: (label, file name, text) of files the run page links to."""
        await self.store.beat(run.org_id, run.id, meter.take())
        report = await self._stopped_report(run, status, error or why, extra)
        ended = await self.store.release(
            run.org_id,
            run.id,
            status=status,
            error=error[:1500],
            step="",
            finished_at=now(),
            **({"outcome": report} if report is not None else {}),
        )
        if ended:
            await self.store.event(run.org_id, run.id, status, error[:300])
            WorkFolder(self.aws, run.org_id, run.workspace_id, run.id).remove()

    async def _saved_state(self, run: Run) -> WorkflowState | None:
        """The run's state at its last checkpoint; None before the first one."""
        thread = {"configurable": {"thread_id": run.id.hex}}
        saved = await self.checkpointer.aget_tuple(thread)  # type: ignore[arg-type]
        if saved is None:
            return None
        values = saved.checkpoint.get("channel_values", {})
        fields = {k: v for k, v in values.items() if k in WorkflowState.model_fields}
        try:
            return WorkflowState.model_validate(fields)
        except ValidationError:
            return None

    async def _stopped_report(
        self, run: Run, status: str, reason: str, extra: Sequence[tuple[str, str, str]] = ()
    ) -> dict[str, Any] | None:
        """A failed or cancelled run's report: were test cases created, were bugs logged. It
        never fails the ending itself: without it the run just has no report."""
        try:
            request = NewRun.model_validate(run.request)
            answers = stopped_answers(
                await self._saved_state(run),
                status=status,
                reason=reason,
                mode=request.mode,
                file_bugs=request.file_bugs,
            )
            place = Path(tempfile.mkdtemp(prefix="aqa-run-report-"))
            try:
                await asyncio.to_thread(write_run_report, answers, place, _report_title(run))
                folder = WorkFolder(self.aws, run.org_id, run.workspace_id, run.id)
                for _, name, text in extra:
                    (place / name).write_text(text, encoding="utf-8")
                published = await folder.publish(
                    place,
                    [("Run report", RUN_REPORT_HTML), *((label, name) for label, name, _ in extra)],
                )
            finally:
                shutil.rmtree(place, ignore_errors=True)
        except Exception as exc:  # the content can hold the customer's data: log the type
            log.warning("run %s: no run report: %s", run.id, type(exc).__name__)
            return None
        earlier = dict(run.outcome or {})  # what a review pause showed, kept
        return {
            **earlier,
            "run_report": [a.as_dict() for a in answers],
            "files": [*published, *earlier.get("files", [])],
        }

    # ---- the engine, wired for this run --------------------------------------------------------

    async def _sources(self, run: Run, request: NewRun) -> tuple[SourceText, ...]:
        found = []
        if request.story.strip():
            found.append(make_source("text", "inline", request.story))
        for upload in await self.store.uploads(run.org_id, list(request.uploads)):
            data = await self.aws.get(upload.key, UPLOAD_LIMITS["story"][1])
            path = work_root(run.id) / "uploads" / Path(upload.key).name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            documents = await asyncio.to_thread(parse.parse_file, path)
            text = "\n\n".join(d.text for d in documents)
            found.append(
                make_source("file", upload.name, text, updated=upload.created_at.isoformat())
            )
        return tuple(found)

    def _deps(
        self,
        run: Run,
        workspace: WorkspaceConfig,
        runner: IsolatedRunner,
        secrets: Mapping[str, str],
        has_uploads: bool,
        request: NewRun,
    ) -> EngineDeps:
        if self._base is not None:
            return self._base
        repository = workspace.repository
        publish = (
            make_publish(repository, self.github)
            if repository is not None and request.open_pull_request
            else None
        )

        def suite(config: EngineConfig, run_id: str, patterns: Any) -> Any:
            return prepare_repo_suite(
                config, run_id, patterns, lister=runner.list_repo_tests, linked_modules=False
            )

        return EngineDeps(
            run=runner.run,
            run_repo=runner.run_repo,
            gate=runner.gate,
            gate_repo=runner.gate_repo,
            list_repo_tests=runner.list_repo_tests,
            browser=runner.browser,
            retriever=lambda config: open_all(
                workspace, run.workspace_id, has_uploads, secrets, config, self.settings
            ),
            prepare_repo_suite=suite,
            # the demo app starts inside the runner; your own app was tested in Settings
            target_problem=lambda _config: None,
            publish=publish,
            linked_modules=False,
        )

    async def _commit(self, run: Run, workspace: WorkspaceConfig, request: NewRun) -> str | None:
        """The branch as a full commit, resolved once and stored with the run."""
        repository = workspace.repository
        if repository is None or not (request.use_repository or request.mode == "repo_tests"):
            return None
        if "commit" in run.frozen:
            return str(run.frozen["commit"])
        token = await self._repository_token(workspace)
        branch = request.branch or repository.branch
        try:
            commit = await asyncio.to_thread(resolve_branch, repository.url, branch, token)
        except CheckoutError as exc:
            raise RunProblem(f"The repository can't be read: {exc}. Check it in Settings.") from exc
        run.frozen = {**run.frozen, "commit": commit, "branch": branch}
        await self.store.change(run.org_id, run.id, frozen=run.frozen)
        return commit

    async def _repository_token(self, workspace: WorkspaceConfig) -> str | None:
        repository = workspace.repository
        if repository is None:
            return None
        return await asyncio.to_thread(self.github.token_for, repository)

    async def _work(self, run: Run, meter: Meter, runner: IsolatedRunner) -> None:
        org = run.org_id
        workspace = WorkspaceConfig.model_validate(run.frozen["config"])
        request = NewRun.model_validate(run.request)
        folder = WorkFolder(self.aws, org, run.workspace_id, run.id)
        thread = {"configurable": {"thread_id": run.id.hex}}
        resume = await self.checkpointer.aget_tuple(thread) is not None  # type: ignore[arg-type]

        secrets = await self.store.secrets(org, run.workspace_id)
        commit = await self._commit(run, workspace, request)
        token = await self._repository_token(workspace) if commit else None
        config = engine_config(
            self.settings,
            workspace,
            secrets,
            run_id=run.id,
            branch_commit=commit,
            repository_token=token,
            max_scenarios=request.max_scenarios,
        )
        if resume:
            await folder.restore()
        else:
            folder.remove()  # what a first attempt left behind
            config.sandbox_dir.mkdir(parents=True, exist_ok=True)
            if request.source_run is not None:
                await folder.copy_tests_of(request.source_run)
        if config.explore_memory_file is not None:
            await folder.restore_memory()
        engine_request = RunRequest(
            run_id=run.id.hex,
            story_id="" if request.jira else f"run-{run.id.hex[:8]}",
            jira=request.jira,
            confluence=request.confluence,
            focus=request.focus,
            sources=() if resume else await self._sources(run, request),
            automation_repo=request.use_repository,
            execute=request.source_run.hex if request.source_run else None,
            repo_tests=request.mode == "repo_tests",
            tests=request.tests,
            file_defects=request.file_bugs,
            commit=request.open_pull_request,
            stub=request.dry_run,
        )
        has_uploads = await self.store.has_knowledge(org, run.workspace_id)
        deps = self._deps(run, workspace, runner, secrets, has_uploads, request)
        first = "Continuing" if resume else "Preparing"
        await self.store.event(org, run.id, "start", first)
        composed = await asyncio.to_thread(
            compose, config, engine_request, deps, run_async=same_thread, resume=resume
        )
        for note in composed.notes:
            await self.store.event(org, run.id, "note", note)

        async def on_step(node: str, update: Mapping[str, Any]) -> None:
            detail = "; ".join(e.detail for e in update.get("events", []))
            await self.store.event(org, run.id, node, detail)
            await self.store.change(org, run.id, step=node, attempts=0)  # progress was made
            if node == "explore_scenarios":
                # its pages and locators are files, not state: if this worker dies, the next one
                # goes on from the checkpoint and writes the tests from them
                await folder.save()

        start = composed.start  # None when resuming: the story is in the checkpoint
        async with self.tracer.run(
            [*config.secret_values(), *secrets.values()],
            run_id=run.id.hex,
            story_id=start.story_id if start else engine_request.story_id or run.id.hex,
            story=start.story if start else "(continued after a review)",
            metadata={
                "org": str(org),
                "workspace": str(run.workspace_id),
                "resume": str(resume).lower(),
                "dry_run": str(request.dry_run).lower(),
            },
        ) as trace:
            service = RunService(
                config,
                composed,
                self.checkpointer,
                run_id=run.id.hex,
                callbacks=[meter, *trace.callbacks],
                on_step=on_step,
            )
            if not resume:
                outcome = await service.start()
            else:
                outcome = await service.resume(await self._answer(run, service))
            trace.finish(outcome.state)
        await self.store.beat(org, run.id, meter.take())
        await folder.save()
        if config.explore_memory_file is not None:
            await folder.save_memory()
        if outcome.question is not None:
            await self._pause(run, outcome)
        else:
            await self._finish(run, request, config, folder, outcome.state)

    async def _answer(self, run: Run, service: RunService) -> Mapping[str, Any] | None:
        """The person's answer, if the question it was given for is still the open one. None:
        go on from the checkpoint (the answer was applied before a worker died)."""
        current = await service.current()
        if run.answer is None or current.question is None:
            return None
        digest = content_hash(review(current.question, current.state))
        if run.answer["question_id"] != question_id(current.interrupt_id, digest):
            return None
        if run.answer["content_hash"] != digest:
            raise RunProblem("The content changed after it was approved. Start the run again.")
        value: Mapping[str, Any] = run.answer["value"]
        return value

    async def _pause(self, run: Run, outcome: Outcome) -> None:
        """Nothing of the run stays in this worker: it may wait for days."""
        if outcome.question is None:
            raise RuntimeError("paused without a question")
        content = review(outcome.question, outcome.state)
        digest = content_hash(content)
        paused = await self.store.release(
            run.org_id,
            run.id,
            status="waiting",
            step=outcome.question["kind"],
            question=content,
            question_id=question_id(outcome.interrupt_id, digest),
            question_hash=digest,
            answer=None,
            attempts=0,
            outcome=results(outcome.state),
        )
        if paused:
            await self.store.event(run.org_id, run.id, "waiting", outcome.question["kind"])
            WorkFolder(self.aws, run.org_id, run.workspace_id, run.id).remove()
            testers = outcome.question["kind"] == "clarify_requirement"
            people = await self.store.reviewers(run.org_id, testers=testers)
            await asyncio.to_thread(tell_reviewers, self.settings, people, run)

    async def _finish(
        self,
        run: Run,
        request: NewRun,
        config: EngineConfig,
        folder: WorkFolder,
        state: WorkflowState,
    ) -> None:
        place = (
            repo_run_dir(config, run.id.hex)
            if request.mode == "repo_tests"
            else run_dir(config, run.id.hex)
        )
        place.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(write_report, state, config, place, record=False)
        status = final_status(state)
        answers = finished_answers(
            state,
            status=status,
            file_bugs=request.file_bugs,
            open_pull_request=request.open_pull_request,
        )
        await asyncio.to_thread(write_run_report, answers, place, _report_title(run))
        files = [("Run report", RUN_REPORT_HTML), ("Report", "report.html")]
        for o in state.execution.outcomes if state.execution else ():
            files += [
                (f"{o.test_id}: {label}", path)
                for label, path in (("screenshot", o.screenshot), ("trace", o.trace))
                if path
            ]
        if status == "done" and state.scripts and not request.dry_run:
            report = {}
            if state.execution is not None:
                made = place / "test-results" / HTML_REPORT
                report = await asyncio.to_thread(shareable_report, made, secrets_of(config))
                if not report:
                    log.warning("run %s: no HTML report for the tests ZIP", run.id)
            (place / "tests.zip").write_bytes(zip_of_tests(state, report))
            files.insert(2, ("Tests (ZIP)", "tests.zip"))
        published = await folder.publish(place, files)
        await folder.save()  # with plan.json, for "Run tests again"
        outcome = {
            **results(state),
            "run_report": [a.as_dict() for a in answers],
            "files": published,
        }
        ended = await self.store.release(
            run.org_id,
            run.id,
            status=status,
            step="",
            outcome=outcome,
            answer=None,
            finished_at=now(),
        )
        if ended:
            for defect in state.filed_defects:
                await self.store.audit(run.org_id, run.id, "jira.bug", key=defect.key)
            if state.commit is not None and state.commit.url:
                await self.store.audit(run.org_id, run.id, "github.pr", url=state.commit.url)
            await self.store.event(run.org_id, run.id, status, outcome["summary"])
            folder.remove()


def _report_title(run: Run) -> str:
    return f"Run report: {run.title or run.id.hex[:8]}"


def _evidence(exc: Exception) -> list[tuple[str, str, str]]:
    """Files for the run page that say why it failed: the customer's own plan, no secret."""
    if isinstance(exc, RepoAnalysisError) and (rejected := exc.rejected_plans()):
        return [("Rejected plan for your test repository", "rejected-change-plan.json", rejected)]
    return []


def _plain(exc: Exception) -> str:
    if isinstance(exc, RepoAnalysisError) and exc.problems:
        return (
            "The plan for your test repository did not pass our checks, after "
            f"{len(exc.attempts)} attempts. No tests were written and your repository is "
            "unchanged. Try again, or run without the repository. "
            f"Why it was refused: {exc.problems[:900]}"
        )
    name = type(exc).__name__
    text = str(exc)
    if "no gated scripts" in text:
        return (
            "The model could not write tests that pass our checks, after two attempts. Nothing "
            "was run. Try a shorter story with one or two criteria, or a larger model."
        )
    if "could not log in" in text:
        return (
            "The agent could not log in to the application, so it saw only the login page. No "
            "tests were written. Try again; if you test your own application, check its test "
            f"users in Settings. ({text[:200]})"
        )
    if "repeat limit" in text or "explor" in text:
        return (
            "The agent could not finish exploring your application. Try again; if it repeats, "
            "check that the story names pages your application has."
        )
    if "AgentError" in name:
        return f"An agent could not finish its step: {text.split(' (sent and')[0][:300]}"
    if any(word in name for word in ("Connect", "Timeout", "API", "Response")):
        return "The language model did not answer. Try again; if it repeats, contact support."
    return "Something went wrong on our side. Try again; if it repeats, contact support."
