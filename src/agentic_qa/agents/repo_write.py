"""Repo Write Agent: the green sandbox tests -> the change plan's files, in the repo's style.

Runs after evaluation, only with --automation-repo, an approved change plan and approved
scripts whose last run was green. One structured call, one retry, no tools; with a local model
one call per file instead (D118, `one_by_one`), each file checked and kept. The model gets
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

A failure here never fails the run: the sandbox tests are already green, or approved failing.
"""

import posixpath
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import httpx
from ai_qe_core.prompts import RenderedPrompt
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from ollama import ResponseError

from agentic_qa.agents.messages import block
from agentic_qa.agents.repo_analysis import framework_text
from agentic_qa.automation.expected_failures import mark_line, mark_problems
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
from agentic_qa.automation_repo.inventory import profile_text
from agentic_qa.automation_repo.port_checks import (
    imports_playwright_test,
    own_test_modules,
    port_problems,
)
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
from agentic_qa.integrations.git import (
    expected_failures,
    failures_accepted,
    marked_scripts,
    should_commit,
)
from agentic_qa.llm import for_structured_output, usage_from, warmer
from agentic_qa.state import (
    ApprovalDecision,
    ChangeItem,
    ChangePlan,
    GeneratedPage,
    ModelUsage,
    NodeEvent,
    RepoChangesDraft,
    RepoCheck,
    RepoFileDraft,
    RepoFileText,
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
MAX_EXAMPLE_CHARS = 5000
FILE_ATTEMPTS = 3  # per file, when the files are written one at a time
SANDBOX_NOTE = (
    "The tests below passed against the app. They use this tool's own layout (a local "
    "./fixtures with one fixture per page object, credentials, pages/*.page.ts). Port their "
    "flows, locators and assertions; do not copy that layout."
)
KNOWN_BUGS_NOTE = (
    "Some of these tests fail because of a filed bug in the app. Their first line, "
    "test.fail(true, 'Known bug ...'), says so: copy that line unchanged as the first line of "
    "the same test, and add test.fail nowhere else."
)
ACCEPTED_NOTE = (
    "Some of these tests fail, and a reviewer approved them as they are. Port every step and "
    "check unchanged: do not fix, weaken or skip them, and add no test.fail."
)
_IMPORT = re.compile(r"""(?:\bfrom\s+|\bimport\s*\(\s*|\bimport\s+)['"](\.{1,2}/[^'"]*)['"]""")
_ONLY = re.compile(r"\b(?:test|it|describe)(?:\.describe)?\.only\s*\(")
_SKIP = re.compile(r"\b(?:test|it|describe)(?:\.describe)?\.(?:skip|fixme)\s*\(")
_RESOLVE_SUFFIXES = ("", ".ts", ".tsx", ".js", ".mjs", "/index.ts", "/index.js")
_FENCE = re.compile(r"```([a-zA-Z]*)[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL)
_NON_IMPORTABLE_SUFFIXES = (".spec.ts", ".test.ts", ".setup.ts", ".teardown.ts")
_MODULE_SUFFIXES = (".ts", ".tsx", ".js", ".mjs")
_CALL_ERRORS = (ResponseError, OutputParserException, TimeoutError, httpx.TimeoutException)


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


def write_message(
    state: WorkflowState,
    root: Path,
    framework: str,
    plan: ChangePlan,
    listed: str = "Files to write (complete content of each): ",
    profile: RepoProfile | None = None,
) -> str:
    to_write = targets(plan)
    parts = [
        f"Story id: {state.story_id}",
        f"Story tag: {story_tag(state.story_id)}",
        change_plan_block(plan),
        listed + ", ".join(f"{p} ({a})" for p, a in sorted(to_write.items())),
    ]
    if profile is not None:
        parts.append(block("repo_profile", profile_text(profile)))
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
    if profile is not None:
        for page_obj in profile.pages:
            if page_obj.path in shown:
                continue
            shown.add(page_obj.path)
            text = read_current(root, page_obj.path)
            if text is None:
                continue
            parts.append(
                block(
                    "repo_file",
                    f"path: {page_obj.path}\naction: reuse\n{text[:MAX_REPO_FILE_SHOWN]}",
                )
            )
    if framework:
        parts.append(framework)
    generated = [
        block("generated_spec", f"file: {path}\n{code}") for path, code in marked_scripts(state)
    ]
    generated += [block("generated_page", f"file: {p.path}\n{p.code}") for p in state.pages]
    note = SANDBOX_NOTE
    if expected_failures(state):
        note = note.replace("passed against", "ran against") + " " + KNOWN_BUGS_NOTE
    elif failures_accepted(state):
        note = note.replace("passed against", "ran against") + " " + ACCEPTED_NOTE
    parts.append(note + "\n" + "\n\n".join(generated))
    return "\n\n".join(parts)


def _is_spec(path: str) -> bool:
    return path.endswith((".spec.ts", ".test.ts"))


def _import_stem(path: str) -> str:
    for suffix in ("/index.ts", "/index.tsx", "/index.js", "/index.mjs", ".ts", ".tsx"):
        if path.endswith(suffix):
            return path.removesuffix(suffix)
    return path


def _relative_import(from_path: str, target_path: str) -> str:
    rel = posixpath.relpath(_import_stem(target_path), posixpath.dirname(from_path) or ".")
    return rel if rel.startswith(".") else f"./{rel}"


def _importable_modules(files: Iterable[str], *, exclude: str = "") -> list[str]:
    out: list[str] = []
    for path in sorted(set(files)):
        if path == exclude or path.startswith("node_modules/"):
            continue
        if not path.endswith(_MODULE_SUFFIXES) or path.endswith(_NON_IMPORTABLE_SUFFIXES):
            continue
        if ".config." in posixpath.basename(path):
            continue
        out.append(path)
    return out


def valid_imports_for(path: str, files: Iterable[str]) -> list[str]:
    """Relative import specifiers reachable from `path`."""
    return [_relative_import(path, f) for f in _importable_modules(files, exclude=path)]


def repair_relative_imports(content: str, path: str, known: set[str]) -> str:
    """Fix off-by-one '../' depth or missing subfolder in relative imports when `known` has
    exactly one matching module; ambiguous or missing modules are left for validation."""
    modules = _importable_modules(known, exclude=path)
    by_stem = {m: _import_stem(m) for m in modules}

    def fix(match: re.Match[str]) -> str:
        spec = match.group(1)
        if _resolves(spec, path, known):
            return match.group(0)
        tail = spec
        while tail.startswith(("./", "../")):
            tail = tail[2:] if tail.startswith("./") else tail[3:]
        for suffix in (".ts", ".tsx", ".js", ".mjs"):
            if tail.endswith(suffix):
                tail = tail.removesuffix(suffix)
                break
        tail = tail.removesuffix("/index")
        exact = [m for m, stem in by_stem.items() if stem == tail]
        if len(exact) == 1:
            fixed = _relative_import(path, exact[0])
            return match.group(0).replace(spec, fixed, 1)
        base = posixpath.basename(tail)
        by_base = [m for m, stem in by_stem.items() if posixpath.basename(stem) == base]
        if len(by_base) == 1:
            fixed = _relative_import(path, by_base[0])
            return match.group(0).replace(spec, fixed, 1)
        return match.group(0)

    return _IMPORT.sub(fix, content)


def _page_matches_existing(
    page: GeneratedPage, root: Path, existing_paths: Iterable[str], names: Mapping[str, str]
) -> bool:
    """True if `page` corresponds to an existing repo page or a planned page_object."""
    page_name = page.model.name.lower()
    page_base = posixpath.basename(page.path)
    url_path = page.model.url_path
    for path in existing_paths:
        if posixpath.basename(path) == page_base:
            return True
        if names.get(path, "").lower() == page_name:
            return True
        if url_path:
            text = read_current(root, path) or ""
            if f"'{url_path}'" in text or f'"{url_path}"' in text:
                return True
    return False


def reconcile_plan(
    plan: ChangePlan, state: WorkflowState, root: Path, profile: RepoProfile
) -> ChangePlan:
    """Ensure every generated page object used by the green scripts has a repo target.
    repo_analysis runs before exploration, so exploration can discover extra pages (e.g.
    CartPage) that the original ChangePlan omitted (f3280777)."""
    scripts = marked_scripts(state)
    if not scripts or not state.pages:
        return plan
    all_code = "\n".join(code for _, code in scripts)
    page_items = [i for i in plan.items if i.kind == "page_object"]
    existing_paths = dict.fromkeys(
        [*(i.path for i in page_items), *(rp.path for rp in profile.pages)]
    )
    names = {rp.path: rp.name for rp in profile.pages} | {i.path: i.symbol for i in page_items}
    folder = next(
        (posixpath.dirname(p) for p in existing_paths if posixpath.dirname(p)),
        "pages",
    )
    added: list[ChangeItem] = []
    for page in state.pages:
        if not re.search(rf"\b{re.escape(page.model.fixture)}\b", all_code):
            continue
        if _page_matches_existing(page, root, existing_paths, names):
            continue
        base = posixpath.basename(page.path)
        target = posixpath.join(folder, base) if folder else base
        if target in {i.path for i in plan.items} or target in {i.path for i in added}:
            continue
        action: RepoWriteAction = "extend" if read_current(root, target) is not None else "create"
        used_in = tuple(
            sid
            for s in state.scripts
            for sid in s.scenario_ids
            if re.search(rf"\b{re.escape(page.model.fixture)}\b", s.code)
        )
        added.append(
            ChangeItem(
                action=action,
                kind="page_object",
                path=target,
                symbol=page.model.name,
                scenario_ids=tuple(dict.fromkeys(used_in)),
                details="",
                reason=f"Generated tests require {page.model.name}.",
            )
        )
    if not added:
        return plan
    return plan.model_copy(update={"items": (*plan.items, *added)})


def writing_order(plan: ChangePlan) -> list[str]:
    """Page objects and helpers, then the fixtures that use them, then the specs."""
    rank = {i.path: 1 for i in plan.items if i.kind == "fixture"}
    return sorted(targets(plan), key=lambda p: (2 if _is_spec(p) else rank.get(p, 0), p))


def without_sketches(plan: ChangePlan) -> ChangePlan:
    """The plan was made before the app was explored; its details hold guessed selectors, names
    and imports, and a small model copies those instead of the ones that ran (D118)."""
    items = tuple(i.model_copy(update={"details": ""}) for i in plan.items)
    return plan.model_copy(update={"items": items})


def _nearest(path: str, candidates: list[str]) -> str | None:
    """The candidate that shares the most leading folders with path."""
    folders = posixpath.dirname(path).split("/")

    def shared(other: str) -> int:
        pairs = zip(folders, posixpath.dirname(other).split("/"), strict=False)
        return next((n for n, (a, b) in enumerate(pairs) if a != b), len(folders))

    return max(sorted(candidates), key=shared, default=None)


def repo_examples(plan: ChangePlan, root: Path, known: set[str]) -> str:
    """One page object and one spec of the repo, the nearest to the new ones: how its files
    really look, whatever the plan's conventions say."""
    in_plan = {i.path for i in plan.items if i.action != "create"}
    parts: list[str] = []
    for suffixes in ((".page.ts",), (".spec.ts", ".test.ts")):
        new = [p for p, a in targets(plan).items() if a == "create" and p.endswith(suffixes)]
        others = [p for p in known if p.endswith(suffixes)]
        if not new or in_plan & set(others):
            continue  # nothing to write, or the message has one already
        if (near := _nearest(new[0], others)) and (text := read_current(root, near)):
            parts.append(block("repo_example", f"path: {near}\n{text[:MAX_EXAMPLE_CHARS]}"))
    return "\n\n".join(parts)


def file_request(
    path: str, action: str, written: Mapping[str, str], valid_imports: Sequence[str] = ()
) -> str:
    """The end of the message: the finished files and the one to write. Everything before it is
    the same for every file, so Ollama reads it once."""
    parts = [block("written_file", f"path: {p}\n{c}") for p, c in written.items()]
    ask = f"Write this file now: {path} ({action})"
    if valid_imports:
        ask += f"\nValid relative imports from {path}: {', '.join(valid_imports)}"
    return "\n\n".join([*parts, ask])


def bugs_to_mark(state: WorkflowState, plan: ChangePlan) -> dict[str, str]:
    """The known failures whose test is written here: not one the plan leaves to a test the
    repo has already, and none when the plan writes no spec file."""
    if not any(p.endswith((".spec.ts", ".test.ts")) for p in targets(plan)):
        return {}
    written = {i for item in plan.items if item.action != "reuse" for i in item.scenario_ids}
    reused = {i for item in plan.items if item.action == "reuse" for i in item.scenario_ids}
    return {i: k for i, k in expected_failures(state).items() if i not in reused - written}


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
    bugs: Mapping[str, str] | None = None,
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
    unmarked = dict(bugs or {})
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
            # With Playwright's own `test` a spec silently skips what the repo's one does, such as
            # its shared browser. A spec of the team that already does so is left alone.
            if imports_playwright_test(f.content) and not imports_playwright_test(old):
                texts = {d.path: d.content for d in draft.files}
                if own := own_test_modules(root, known_files, texts):
                    sources = ", ".join(f"'{_relative_import(f.path, m)}'" for m in own[:5])
                    problems.append(
                        f"{f.path}: import `test` and `expect` from the repo's own fixtures "
                        f"({sources}), not from Playwright: the repo's `test` sets up the browser"
                    )
            marked, wrong = mark_problems(old, f.content, bugs or {})
            unmarked = {i: k for i, k in unmarked.items() if i not in marked}
            problems += [f"{f.path}: {w}" for w in wrong]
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
            valid = valid_imports_for(f.path, known)
            hint = f"; valid relative imports from {f.path}: {', '.join(valid)}" if valid else ""
            problems.append(
                f"{f.path}: imports that resolve to no repo file: {', '.join(bad)}; "
                f"import from the repo's own files (see the profile and <repo_file> paths){hint}"
            )
        if any(s and s in f.content for s in secrets):
            problems.append(
                f"{f.path}: contains a test user's password; take credentials from the repo's "
                "data / env files instead"
            )
    if unmarked:
        lines = "; ".join(mark_line(i, k) for i, k in unmarked.items())
        problems.append(f"missing as the first line of the test that fails because of it: {lines}")
    return problems


# ---- nodes --------------------------------------------------------------------------------


def _fenced_file(raw: AIMessage) -> RepoFileText | None:
    """Fallback when a local model emitted a fenced TS block instead of valid JSON."""
    text = raw.content if isinstance(raw.content, str) else ""
    if not text:
        return None
    blocks = [
        m.group(2).strip()
        for m in _FENCE.finditer(text)
        if m.group(1).lower() in ("", "ts", "typescript", "tsx", "js", "mjs")
        and m.group(2).strip()
        and not m.group(2).lstrip().startswith("{")
    ]
    if not blocks:
        return None
    best = max(blocks, key=len)
    return RepoFileText(content=best + "\n")


def make_repo_write_node(
    model: BaseChatModel,
    prompt: RenderedPrompt,
    *,
    root: Path,
    profile: RepoProfile,
    secrets: tuple[str, ...] = (),
    file_prompt: RenderedPrompt | None = None,
) -> Node:
    """file_prompt: write the files one at a time with it (local models)."""
    structured = for_structured_output(model).with_structured_output(
        RepoChangesDraft, include_raw=True
    )
    system = SystemMessage(prompt.text)
    framework = framework_text(root, profile)

    def skipped(why: str) -> Update:
        return {"events": [NodeEvent(node="repo_write", detail=f"skipped ({why})")]}

    def one_by_one(
        state: WorkflowState, plan: ChangePlan, known: set[str], ask: RenderedPrompt
    ) -> Update:
        """D118: one answer per file, checked and kept, so a bad answer costs one file."""
        expected, bugs, tag = targets(plan), bugs_to_mark(state, plan), story_tag(state.story_id)
        order = writing_order(plan)
        specs = [p for p in order if _is_spec(p)]
        all_files = known | set(order)
        first = for_structured_output(model).with_structured_output(RepoFileText, include_raw=True)
        again = for_structured_output(warmer(model)).with_structured_output(
            RepoFileText, include_raw=True
        )
        shared = write_message(
            state,
            root,
            framework,
            without_sketches(plan),
            "Files of this change, written one at a time: ",
            profile=profile,
        )
        if examples := repo_examples(plan, root, known):
            shared += f"\n\n{examples}"
        generated = [code for _, code in marked_scripts(state)] + [p.code for p in state.pages]
        written: dict[str, str] = {}
        notes: list[str] = []
        usage: list[ModelUsage] = []
        tries: list[str] = []

        def failed(why: str) -> Update:
            detail = f"error={why}"[:600]
            return {"usage": usage, "events": [NodeEvent(node="repo_write", detail=detail)]}

        for path in order:
            # a bug's mark belongs to the spec planned for its scenario, else to the last spec
            planned = {i for item in plan.items if item.path == path for i in item.scenario_ids}
            others = {
                i
                for item in plan.items
                if item.path in specs and item.path != path
                for i in item.scenario_ids
            }
            mine = {
                i: k
                for i, k in bugs.items()
                if path in specs and (i in planned or (path == specs[-1] and i not in others))
            }
            request = file_request(
                path,
                expected[path],
                written,
                valid_imports=valid_imports_for(path, known | set(written)),
            )
            error, last = "", ""
            for attempt in range(1, FILE_ATTEMPTS + 1):
                text = f"{shared}\n\n{request}"
                if error:
                    text += (
                        "\n\n"
                        + (block("your_last_answer", last) + "\n\n" if last else "")
                        + f"It did not pass the checks: {error[:MAX_ERROR_CHARS]}\n"
                        "Write the complete file again with this corrected."
                    )
                messages = [SystemMessage(ask.text), HumanMessage(text)]
                try:
                    out = cast(dict[str, Any], (first if attempt == 1 else again).invoke(messages))
                except _CALL_ERRORS as exc:
                    error, last = f"the model call failed: {exc}", ""
                    continue
                raw = cast(AIMessage, out["raw"])
                usage.append(usage_from(raw, node="repo_write", prompt_version=ask.version_id))
                answer = out["parsed"]
                if not isinstance(answer, RepoFileText):
                    answer = _fenced_file(raw)
                if not isinstance(answer, RepoFileText):
                    error, last = str(out["parsing_error"]), ""
                    continue
                content = repair_relative_imports(answer.content, path, all_files)
                one = RepoChangesDraft(files=(RepoFileDraft(path=path, content=content),))
                problems = repo_change_problems(
                    one, {path: expected[path]}, root, known | set(written), secrets, tag, mine
                ) + port_problems(
                    path,
                    content,
                    root=root,
                    known=known,
                    written=written,
                    generated=generated,
                )
                if not problems:
                    written[path] = content
                    notes += [answer.notes] if answer.notes else []
                    tries.append(f"{posixpath.basename(path)}:{attempt}")
                    break
                error, last = "; ".join(problems), content
            else:
                return failed(
                    f"{path} not written after {FILE_ATTEMPTS} attempts "
                    f"({len(written)} of {len(order)} files done): {error[:300]}"
                )
        draft = RepoChangesDraft(
            files=tuple(RepoFileDraft(path=p, content=c) for p, c in written.items())
        )
        if problems := repo_change_problems(draft, expected, root, known, secrets, tag, bugs):
            return failed("; ".join(problems))
        changes = build_changes(
            root,
            commit=plan.repo_commit,
            branch=branch_name(state.story_id, state.run_id),
            contents=written,
            actions=expected,
            notes=" ".join(notes)[:1000],
        )
        detail = (
            f"files={len(changes.files)} +{sum(f.added for f in changes.files)} "
            f"-{sum(f.removed for f in changes.files)} branch={changes.branch} "
            f"attempts={','.join(tries)}"
        )
        return {
            "repo_changes": changes,
            "usage": usage,
            "events": [NodeEvent(node="repo_write", detail=detail)],
        }

    def repo_write(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.change_plan
        if plan is None or not _approved(state.change_plan_approval):
            return skipped("no approved change plan")
        if not should_commit(state):
            return skipped("scripts not approved or not green")
        plan = reconcile_plan(plan, state, root, profile)
        expected = targets(plan)
        if not expected:
            return skipped("the change plan only reuses files")
        try:
            known = tracked_files(root)
        except CheckoutError as exc:
            return {"events": [NodeEvent(node="repo_write", detail=f"error={exc}"[:300])]}
        if file_prompt is not None:
            return one_by_one(state, plan, known, file_prompt)
        bugs = bugs_to_mark(state, plan)
        messages: list[BaseMessage] = [
            system,
            HumanMessage(write_message(state, root, framework, plan, profile=profile)),
        ]
        usage: list[ModelUsage] = []
        error = ""
        all_files = known | set(expected)
        for attempt in (1, 2):
            try:
                out = cast(dict[str, Any], structured.invoke(messages))
            except _CALL_ERRORS as exc:
                error = f"the model call failed: {exc}"
                continue
            raw = cast(AIMessage, out["raw"])
            usage.append(usage_from(raw, node="repo_write", prompt_version=prompt.version_id))
            draft = out["parsed"]
            if isinstance(draft, RepoChangesDraft):
                draft = RepoChangesDraft(
                    files=tuple(
                        RepoFileDraft(
                            path=f.path,
                            content=repair_relative_imports(f.content, f.path, all_files),
                        )
                        for f in draft.files
                    ),
                    notes=draft.notes,
                )
                problems = repo_change_problems(
                    draft, expected, root, known, secrets, story_tag(state.story_id), bugs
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
