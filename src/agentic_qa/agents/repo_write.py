"""Repo Write Agent: the green sandbox tests -> the change plan's files, in the repo's style.

Runs after evaluation, only with --automation-repo, an approved change plan and approved
scripts whose last run was green. One structured call, one retry, no tools. The model gets
(all data, in the HumanMessage):

- the approved change plan and its conventions;
- the full current text of every reuse / extend file it names (read from the clone);
- the framework files (config, base page, fixtures index, README);
- the generated specs and page objects that passed: the source of truth for flows,
  locators and assertions, written in this app's own layout.

It answers with the COMPLETE new content of each extend / create file. Code checks it
(the right paths, nothing removed from an extended file, imports that resolve, no
`.only`, no demo password), then builds the diff a human approves. `apply_repo_changes`
writes the approved files to the clone's working tree on a new local branch. With --commit,
commit_tests commits them there after its own approval (D93); nothing is ever pushed.

A failure here never fails the run: the sandbox tests are already green.
"""

import posixpath
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agentic_qa.agents.messages import block
from agentic_qa.agents.repo_analysis import framework_text
from agentic_qa.automation.tags import has_tag, story_tag, tag_example
from agentic_qa.automation_repo.apply import (
    ApplyError,
    apply_changes,
    branch_name,
    build_changes,
    read_current,
)
from agentic_qa.automation_repo.checkout import CheckoutError, tracked_files
from agentic_qa.automation_repo.chunking import analyze
from agentic_qa.automation_repo.render import change_plan_block
from agentic_qa.automation_repo.suite import (
    MAX_TESTS,
    SuiteError,
    importers,
    listed_tests,
    make_copy,
    manifest,
    repo_run_dir,
    spec_path,
)
from agentic_qa.engine.config import EngineConfig
from agentic_qa.execution.report import parse_report
from agentic_qa.execution.runner import RunOutput
from agentic_qa.graph import Node, Update
from agentic_qa.integrations.git import should_commit
from agentic_qa.llm import usage_from
from agentic_qa.state import (
    ApprovalDecision,
    ChangePlan,
    ModelUsage,
    NodeEvent,
    RepoChangesDraft,
    RepoCheck,
    RepoProfile,
    RepoSuite,
    RepoTest,
    RepoWriteAction,
    WorkflowState,
)

RepoRunner = Callable[[Path, EngineConfig, RepoSuite], RunOutput]
Lister = Callable[[Path, EngineConfig], dict[str, Any]]
MAX_REPO_FILE_SHOWN = 20_000  # chars of one current repo file in the message
MAX_ERROR_CHARS = 1500
SANDBOX_NOTE = (
    "The tests below passed against the app. They use this tool's own layout (a local "
    "./fixtures with one fixture per page object, demoPassword, pages/*.page.ts). Port their "
    "flows, locators and assertions; do not copy that layout."
)
_IMPORT = re.compile(r"""(?:\bfrom\s+|\bimport\s*\(\s*|\bimport\s+)['"](\.{1,2}/[^'"]*)['"]""")
_ONLY = re.compile(r"\b(?:test|it|describe)(?:\.describe)?\.only\s*\(")
_SKIP = re.compile(r"\b(?:test|it|describe)(?:\.describe)?\.(?:skip|fixme)\s*\(")
_RESOLVE_SUFFIXES = ("", ".ts", ".tsx", ".js", ".mjs", "/index.ts", "/index.js")


def _approved(decision: ApprovalDecision | None) -> bool:
    return decision is not None and decision.approved


def targets(plan: ChangePlan) -> dict[str, RepoWriteAction]:
    """The files to write: every extend / create item's path (reuse files stay as they are)."""
    out: dict[str, RepoWriteAction] = {}
    for item in plan.items:
        if item.action == "extend":
            out[item.path] = "extend"
        elif item.action == "create":
            out.setdefault(item.path, "create")
    return out


# ---- message ------------------------------------------------------------------------------


def write_message(state: WorkflowState, root: Path, framework: str, plan: ChangePlan) -> str:
    to_write = targets(plan)
    parts = [
        f"Story id: {state.story_id}",
        f"Story tag: {story_tag(state.story_id)}",
        change_plan_block(plan),
        "Files to write (complete content of each): "
        + ", ".join(f"{p} ({a})" for p, a in sorted(to_write.items())),
    ]
    shown: set[str] = set()
    for item in plan.items:
        if item.action == "create" or item.path in shown:
            continue
        shown.add(item.path)
        text = read_current(root, item.path)
        if text is None:
            continue
        action = to_write.get(item.path, "reuse")
        body = text[:MAX_REPO_FILE_SHOWN]
        parts.append(block("repo_file", f"path: {item.path}\naction: {action}\n{body}"))
    if framework:
        parts.append(framework)
    generated = [block("generated_spec", f"file: {s.path}\n{s.code}") for s in state.scripts]
    generated += [block("generated_page", f"file: {p.path}\n{p.code}") for p in state.pages]
    parts.append(SANDBOX_NOTE + "\n" + "\n\n".join(generated))
    return "\n\n".join(parts)


# ---- checks (code, not the model) ---------------------------------------------------------


def _resolves(spec: str, path: str, known: set[str]) -> bool:
    base = posixpath.normpath(posixpath.join(posixpath.dirname(path), spec))
    if base.startswith("../") or base == "..":
        return False
    candidates = {base + s for s in _RESOLVE_SUFFIXES}
    if base.endswith(".js"):  # TS projects may import './x.js' for './x.ts'
        candidates.add(base.removesuffix(".js") + ".ts")
    return bool(candidates & known)


def _lost(old: str, new: str, path: str) -> list[str]:
    """What an extended file declared that the new content no longer does."""
    before = analyze(path, old.encode("utf-8"))
    after = analyze(path, new.encode("utf-8"))
    lost = [f"test '{t}'" for t in before.tests if t not in after.tests]
    members = {c.name: set(c.members) for c in after.classes}
    for c in before.classes:
        if c.name not in members:
            lost.append(f"class {c.name}")
        else:
            lost += [f"{c.name}.{m}" for m in c.members if m not in members[c.name]]
    lost += [f"fixture {f}" for f in before.fixtures if f not in after.fixtures]
    return lost


def repo_change_problems(
    draft: RepoChangesDraft,
    expected: dict[str, RepoWriteAction],
    root: Path,
    known_files: set[str],
    secrets: tuple[str, ...] = (),
    tag: str = "",
) -> list[str]:
    """What makes a schema-valid answer unacceptable. Empty list = accept."""
    problems: list[str] = []
    paths = [f.path for f in draft.files]
    if dupes := sorted({p for p in paths if paths.count(p) > 1}):
        problems.append(f"files listed twice: {', '.join(dupes)}")
    if extra := sorted(set(paths) - set(expected)):
        problems.append(
            f"not extend / create items of the change plan, leave them out: {', '.join(extra)}"
        )
    if missing := sorted(set(expected) - set(paths)):
        problems.append(f"missing files (the complete content of each): {', '.join(missing)}")
    known = known_files | set(paths)
    for f in draft.files:
        action = expected.get(f.path)
        if action is None:
            continue
        try:
            current = read_current(root, f.path)
        except ApplyError as exc:
            problems.append(str(exc))
            continue
        if action == "create" and current is not None:
            problems.append(f"{f.path}: exists in the repo; it was planned as create")
            continue
        if action == "extend":
            if current is None:
                problems.append(f"{f.path}: not in the repo; it was planned as extend")
                continue
            if lost := _lost(current, f.content, f.path):
                problems.append(
                    f"{f.path}: keep everything the file has, these are gone: "
                    + ", ".join(lost[:8])
                )
        old = current or ""
        if f.path.endswith((".spec.ts", ".test.ts")):
            if not analyze(f.path, f.content.encode("utf-8")).tests:
                problems.append(f"{f.path}: a spec file needs at least one test(...)")
            if len(_ONLY.findall(f.content)) > len(_ONLY.findall(old)):
                problems.append(f"{f.path}: remove .only")
            if len(_SKIP.findall(f.content)) > len(_SKIP.findall(old)):
                problems.append(f"{f.path}: no new skipped or fixme tests")
            if tag and not has_tag(f.content, tag):
                problems.append(
                    f"{f.path}: tag every test you add with the story, next to the repo's own "
                    f"tags: {tag_example(tag)}"
                )
        bad = sorted(
            {s for s in _IMPORT.findall(f.content) if not _resolves(s, f.path, known)}
            - set(_IMPORT.findall(old))
        )
        if bad:
            problems.append(
                f"{f.path}: imports that resolve to no repo file: {', '.join(bad)}; "
                "import from the repo's own files (see the profile and <repo_file> paths)"
            )
        if any(s and s in f.content for s in secrets):
            problems.append(
                f"{f.path}: contains the demo password; take credentials from the repo's "
                "data / env files instead"
            )
    return problems


# ---- nodes --------------------------------------------------------------------------------


def make_repo_write_node(
    model: BaseChatModel,
    prompt: RenderedPrompt,
    *,
    root: Path,
    profile: RepoProfile,
    secrets: tuple[str, ...] = (),
) -> Node:
    structured = model.with_structured_output(RepoChangesDraft, include_raw=True)
    system = SystemMessage(prompt.text)
    framework = framework_text(root, profile)

    def skipped(why: str) -> Update:
        return {"events": [NodeEvent(node="repo_write", detail=f"skipped ({why})")]}

    def repo_write(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.change_plan
        if plan is None or not _approved(state.change_plan_approval):
            return skipped("no approved change plan")
        if not should_commit(state):
            return skipped("scripts not approved or not green")
        expected = targets(plan)
        if not expected:
            return skipped("the change plan only reuses files")
        try:
            known = tracked_files(root)
        except CheckoutError as exc:
            return {"events": [NodeEvent(node="repo_write", detail=f"error={exc}"[:300])]}
        messages: list[BaseMessage] = [
            system,
            HumanMessage(write_message(state, root, framework, plan)),
        ]
        usage: list[ModelUsage] = []
        error = ""
        for attempt in (1, 2):
            out = cast(dict[str, Any], structured.invoke(messages))
            raw = cast(AIMessage, out["raw"])
            usage.append(usage_from(raw, node="repo_write", prompt_version=prompt.version_id))
            draft = out["parsed"]
            if isinstance(draft, RepoChangesDraft):
                problems = repo_change_problems(
                    draft, expected, root, known, secrets, story_tag(state.story_id)
                )
                if not problems:
                    changes = build_changes(
                        root,
                        commit=plan.repo_commit,
                        branch=branch_name(state.story_id, state.run_id),
                        contents={f.path: f.content for f in draft.files},
                        actions=expected,
                        notes=draft.notes,
                    )
                    detail = (
                        f"attempt={attempt} files={len(changes.files)} "
                        f"+{sum(f.added for f in changes.files)} "
                        f"-{sum(f.removed for f in changes.files)} branch={changes.branch}"
                        + (f" first_try={error[:300]!r}" if error else "")
                    )
                    return {
                        "repo_changes": changes,
                        "usage": usage,
                        "events": [NodeEvent(node="repo_write", detail=detail)],
                    }
                error = "; ".join(problems)
            else:
                error = str(out["parsing_error"])
            messages.append(
                HumanMessage(
                    f"Your files did not pass the checks: {error[:MAX_ERROR_CHARS]}\n"
                    "Answer again with the complete content of every file."
                )
            )
        detail = f"error=no acceptable files after 2 attempts: {error[:300]}"
        return {"usage": usage, "events": [NodeEvent(node="repo_write", detail=detail)]}

    return repo_write


def make_apply_repo_changes_node(root: Path) -> Node:
    def apply_repo_changes(state: WorkflowState) -> Update:
        changes = state.repo_changes
        if changes is None or not _approved(state.repo_changes_approval):
            raise ApplyError("apply_repo_changes ran without approved changes")
        try:
            result = apply_changes(root, changes)
        except ApplyError as exc:
            detail = f"error={str(exc)[:300]}"
            return {"events": [NodeEvent(node="apply_repo_changes", detail=detail)]}
        detail = f"branch={result.branch} files={len(result.files)} (not committed)"
        return {
            "repo_write": result,
            "events": [NodeEvent(node="apply_repo_changes", detail=detail)],
        }

    return apply_repo_changes


def make_check_repo_changes_node(
    settings: EngineConfig, clone: Path, run: RepoRunner, lister: Lister, *, linked: bool = True
) -> Node:
    """The specs just written to the clone, run once in a sandbox copy before any commit:
    static checks alone let a failing test into the repo. repo_commit_draft refuses a failed
    check. No node_modules in the clone (terminal) = not run, and the commit gate says so."""

    def check_repo_changes(state: WorkflowState) -> Update:
        written = state.repo_write
        if written is None:
            return {}
        folder = repo_run_dir(settings, f"{state.run_id}-check")

        def result(check: RepoCheck) -> Update:
            passed = sum(o.status == "passed" for o in check.outcomes)
            detail = (
                f"passed={passed}/{len(check.outcomes)} failed={check.failed}"
                if check.ran
                else f"not run ({check.detail[:300]})"
            )
            return {
                "repo_check": check,
                "events": [NodeEvent(node="check_repo_changes", detail=detail)],
            }

        if linked and not (clone / "node_modules" / ".bin" / "playwright").is_file():
            return result(RepoCheck(ran=False, detail=f"run `npm ci` in {clone.name} first"))
        try:
            make_copy(clone, folder, linked_modules=linked)
            listed = listed_tests(lister(folder, settings), settings.repo_project)
            # a changed spec: its tests. Only page objects changed: every test importing one
            base = RepoSuite(
                repo_url=str(settings.automation_repo_url or "local"),
                repo_commit=state.repo_changes.repo_commit if state.repo_changes else "0" * 40,
                project=settings.repo_project,
                tests=tuple(listed) or _none(),
                manifest={},
            )
            changed = set(written.files)
            tests = [t for t in listed if spec_path(folder, t) in changed]
            for path in changed:
                tests += [t for t in importers(folder, base, path) if t not in tests]
            if not tests:
                return result(RepoCheck(ran=True, detail="no listed test uses the written files"))
            suite = base.model_copy(
                update={"tests": tuple(tests[:MAX_TESTS]), "manifest": manifest(folder)}
            )
            out = run(folder, settings, suite)
            if out.report is None:
                return result(RepoCheck(ran=True, detail=f"no report: {out.stderr_tail}"[:1500]))
            outcomes = parse_report(out.report, folder, repo=suite)
        except (SuiteError, RuntimeError, OSError, ValueError) as exc:
            return result(RepoCheck(ran=True, detail=str(exc)[:1500]))  # = failed: no commit
        return result(RepoCheck(ran=True, outcomes=outcomes))

    return check_repo_changes


def _none() -> tuple[RepoTest, ...]:
    raise SuiteError("Playwright lists no test in the repo")


def make_heal_changes_node(settings: EngineConfig, clone: Path) -> Node:
    """--repo-tests (D91): the page files approved heals rewrote in the copy, as a diff
    against the clone; the existing approve_repo_changes gate then writes them to a new local
    branch of the clone (apply_repo_changes). No model, no commit, no push."""

    def repo_write(state: WorkflowState) -> Update:
        suite = state.repo_suite
        if suite is None or not suite.healed:
            return {}
        folder = repo_run_dir(settings, state.run_id)
        try:
            contents = {path: (folder / path).read_text(encoding="utf-8") for path in suite.healed}
            last = state.execution
            status = (
                f"run {last.run_number}: {len(last.outcomes) - len(last.failed)}/"
                f"{len(last.outcomes)} passed"
                if last
                else "not run"
            )
            changes = build_changes(
                clone,
                commit=suite.repo_commit,
                branch=branch_name(state.story_id, state.run_id),
                contents=contents,
                actions=dict.fromkeys(contents, "extend"),
                notes=f"Locator heals approved in run {state.run_id[:8]} ({status}).",
            )
        except (ApplyError, OSError) as exc:
            detail = f"error={str(exc)[:300]}"
            return {"events": [NodeEvent(node="repo_write", detail=detail)]}
        detail = f"heals={len(contents)} files={','.join(contents)}"
        return {"repo_changes": changes, "events": [NodeEvent(node="repo_write", detail=detail)]}

    return repo_write
