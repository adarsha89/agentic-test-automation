"""Execution report of one run (Step 12), built by code from the final WorkflowState.

story -> requirement -> scenarios -> scripts -> runs -> results -> diagnoses -> healing
events -> quality -> integrations -> model usage + cost + cache per agent -> prompt-version
comparison (from the run history) -> trace link -> event trail.

The sections are DATA (Section, Table, Link); render_markdown and render_html turn the same
data into both formats, so they can't disagree. Every text from a run (story, errors, page
content) is escaped in HTML: it is untrusted.
"""

import hashlib
import html
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_qa.automation_repo.render import change_plan_markdown
from agentic_qa.cost import cost_usd
from agentic_qa.engine.config import EngineConfig
from agentic_qa.integrations.git import failures_accepted
from agentic_qa.state import WorkflowState

HISTORY_FILE = "history.jsonl"
MAX_CELL = 160


@dataclass(frozen=True)
class Link:
    text: str
    href: str  # relative to the report's folder


Cell = str | Link


@dataclass(frozen=True)
class Table:
    headers: tuple[str, ...]
    rows: list[tuple[Cell, ...]]


@dataclass(frozen=True)
class Section:
    title: str
    lines: list[str] = field(default_factory=list)
    table: Table | None = None


def _cut(text: str | None, n: int = MAX_CELL) -> str:
    one = " ".join((text or "").split())
    return one if len(one) <= n else one[: n - 1] + "…"


def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _who(decision: Any) -> str:
    if decision is None:
        return "not asked"
    verdict = "approved" if decision.approved else "rejected"
    return f"{verdict} by {decision.reviewer}"


# ---- model usage, cost, cache --------------------------------------------------------------


def usage_rows(state: WorkflowState, settings: EngineConfig) -> list[tuple[Cell, ...]]:
    acc: dict[tuple[str, str], list[int | None]] = {}
    written: Counter[tuple[str, str]] = Counter()
    for u in state.usage:
        row = acc.setdefault((u.node, u.prompt_version), [0, 0, 0, None])
        row[0] = (row[0] or 0) + 1
        row[1] = (row[1] or 0) + u.input_tokens
        row[2] = (row[2] or 0) + u.output_tokens
        if u.cached_input_tokens is not None:  # None = the provider didn't report it
            row[3] = (row[3] or 0) + u.cached_input_tokens
        written[u.node, u.prompt_version] += u.cache_write_tokens or 0
    rows: list[tuple[Cell, ...]] = []
    for (node, version), (calls, tin, tout, cached) in sorted(acc.items()):
        tin, tout = tin or 0, tout or 0
        ratio = f"{cached / tin:.2f}" if cached is not None and tin else "n/a"
        cost = cost_usd(
            settings,
            tokens_in=tin,
            tokens_out=tout,
            cache_read=cached or 0,
            cache_written=written[node, version],
        )
        rows.append((node, version, str(calls), str(tin), str(tout), ratio, f"${cost:.4f}"))
    return rows


# ---- run history: the prompt-version comparison --------------------------------------------


def run_summary(state: WorkflowState) -> dict[str, Any]:
    run = state.execution
    per_node: dict[str, dict[str, int]] = {}
    for u in state.usage:
        n = per_node.setdefault(u.node, {"calls": 0, "input": 0, "output": 0})
        n["calls"] += 1
        n["input"] += u.input_tokens
        n["output"] += u.output_tokens
    return {
        "run_id": state.run_id,
        "story_id": state.story_id,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "prompt_versions": dict(state.prompt_versions),
        "scores": dict(state.quality.scores) if state.quality else {},
        "first_run_pass_rate": _pass_rate(state.run_history[0]) if state.run_history else None,
        "final_pass_rate": _pass_rate(run) if run else None,
        "usage": per_node,
    }


def _pass_rate(run: Any) -> float | None:
    n = len(run.outcomes)
    return round(sum(o.status == "passed" for o in run.outcomes) / n, 3) if n else None


def append_history(reports_dir: Path, summary: dict[str, Any]) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / HISTORY_FILE
    with path.open("a+b") as f:
        # a run killed mid-write leaves a torn last line: end it, so this record stays whole
        torn = f.tell() > 0 and (f.seek(-1, 2), f.read(1))[1] != b"\n"
        line = json.dumps(summary, sort_keys=True) + "\n"
        f.write((("\n" if torn else "") + line).encode("utf-8"))


def read_history(reports_dir: Path) -> list[dict[str, Any]]:
    path = reports_dir / HISTORY_FILE
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:  # a torn line from a killed run: skip it, keep the rest
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


# agent (prompt_versions key) -> node name(s) in ModelUsage
_NODES = {
    "requirement": ("requirement",),
    "test_design": ("test_design",),
    "automation_explore": ("automation_explore",),
    "automation_write": ("automation_write",),
    "failure_analysis": ("failure_analysis",),
    "self_healing": ("self_healing",),
}


def prompt_comparison(history: Sequence[dict[str, Any]]) -> list[tuple[Cell, ...]]:
    """Per agent and prompt version: runs, mean first-run pass rate, tokens per call."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for h in history:
        for agent, version in (h.get("prompt_versions") or {}).items():
            groups.setdefault((agent, version), []).append(h)
    rows: list[tuple[Cell, ...]] = []
    for (agent, version), runs in sorted(groups.items()):
        rates = [r["first_run_pass_rate"] for r in runs if r.get("first_run_pass_rate") is not None]
        calls = tokens = 0
        for r in runs:
            for node in _NODES.get(agent, (agent,)):
                u = (r.get("usage") or {}).get(node) or {}
                calls += int(u.get("calls", 0))
                tokens += int(u.get("input", 0)) + int(u.get("output", 0))
        mean = f"{sum(rates) / len(rates):.2f}" if rates else "n/a"
        per_call = f"{tokens / calls:.0f}" if calls else "n/a"
        rows.append((agent, version, str(len(runs)), mean, per_call))
    return rows


# ---- sections -----------------------------------------------------------------------------


def _artifact(path: str | None, label: str) -> Cell:
    return Link(label, path) if path else ""


def build_sections(
    state: WorkflowState, settings: EngineConfig, history: Sequence[dict[str, Any]]
) -> list[Section]:
    s: list[Section] = []
    q = state.quality
    final = state.execution
    passed = sum(o.status == "passed" for o in final.outcomes) if final else 0
    summary = [
        f"Run `{state.run_id}`, story **{state.story_id}**"
        + (f" (Jira {state.story_key})" if state.story_key else ""),
        f"Final run: {passed}/{len(final.outcomes)} passed (run {final.run_number})"
        if final
        else "No test run.",
        f"Quality: {q.summary}" if q else "Quality: not measured",
    ]
    if state.trace_url:
        summary.append(f"Trace: {state.trace_url}")
    s.append(Section("Summary", summary))
    sources = [
        f"- {src.kind} `{src.ref}`"
        + (f" {_cut(src.title, 120)}" if src.title else "")
        + f" ({src.chars} chars{', cut' if src.truncated else ''})"
        for src in state.sources
    ]
    s.append(Section("Story", [*sources, _cut(state.story, 2000)]))

    if state.requirement:
        req = state.requirement
        rows: list[tuple[Cell, ...]] = [(c.id, _cut(c.text)) for c in req.acceptance_criteria]
        lines = [
            f"Clarified: {c.question} → {c.answer} ({c.reviewer})" for c in state.clarifications
        ]
        if req.not_covered:  # "What to cover" left them out
            lines.append(f"What to cover: {_cut(state.focus)}")
            lines += [f"Not covered, {c.id}: {_cut(c.text)}" for c in req.not_covered]
        s.append(Section(f"Requirement: {req.title}", lines, Table(("criterion", "text"), rows)))

    if state.plan:
        rows = [
            (
                sc.id,
                str(sc.relative_priority or "-"),
                sc.kind,
                ", ".join(sc.criterion_ids),
                _cut(sc.title),
            )
            for sc in state.plan.scenarios
        ]
        s.append(
            Section(
                "Test plan",
                [],
                Table(("scenario", "relative priority", "kind", "criteria", "title"), rows),
            )
        )

    if state.change_plan:
        cp = state.change_plan
        rows = [
            (str(n), i.action, i.kind, i.path, _cut(i.symbol), ", ".join(i.scenario_ids),
             _cut(i.reason))
            for n, i in enumerate(cp.items, start=1)
        ]  # fmt: skip
        s.append(
            Section(
                "Change plan (automation repo)",
                [
                    f"Repo: {cp.repo_url} @ `{cp.repo_commit[:12]}` ({cp.repo_kind})",
                    f"Approval: {_who(state.change_plan_approval)}",
                    f"Conventions: {_cut(cp.conventions, 600)}",
                ],
                Table(("#", "action", "kind", "path", "symbol", "scenarios", "why"), rows),
            )
        )

    if state.repo_changes:
        rc = state.repo_changes
        written = state.repo_write
        committed = state.commit is not None and state.commit.target == "automation_repo"
        status = (
            f"written to the working tree on `{written.branch}`, "
            + ("committed (not pushed)" if committed else "not committed")
            if written
            else "not written"
        )
        rows = [(f.path, f.action, f"+{f.added}", f"-{f.removed}") for f in rc.files]
        s.append(
            Section(
                "Automation repo changes",
                [
                    f"Branch: `{rc.branch}` from `{rc.repo_commit[:12]}`: {status}",
                    f"Approval: {_who(state.repo_changes_approval)}",
                    *([f"Notes: {_cut(rc.notes, 600)}"] if rc.notes else []),
                    "Diff: `repo_changes.diff` in this folder",
                ],
                Table(("file", "action", "added", "removed"), rows),
            )
        )

    if state.scripts or state.pages:
        rows = [(sc.path, ", ".join(sc.scenario_ids), _sha8(sc.code)) for sc in state.scripts]
        rows += [(p.path, "page object", _sha8(p.code)) for p in state.pages]
        s.append(
            Section(
                "Scripts and page objects",
                [f"Approval: {_who(state.script_approval)}"],
                Table(("file", "scenarios", "sha256[:8]"), rows),
            )
        )

    if state.run_history:
        rows = []
        for r in state.run_history:
            ok = sum(o.status == "passed" for o in r.outcomes)
            rows.append(
                (
                    str(r.run_number),
                    str(len(r.outcomes)),
                    str(ok),
                    str(len(r.failed)),
                    f"{r.duration_ms / 1000:.1f} s",
                )
            )
        s.append(Section("Runs", [], Table(("run", "tests", "passed", "failed", "duration"), rows)))

    if final:
        rows = [
            (
                o.test_id,
                o.status,
                f"{o.duration_ms / 1000:.1f} s",
                _cut((o.error or "").splitlines()[0] if o.error else ""),
                _artifact(o.trace, "trace"),
                _artifact(o.screenshot, "screenshot"),
            )
            for o in final.outcomes
        ]
        s.append(
            Section(
                f"Results of run {final.run_number}",
                ["Open a trace: `npx playwright show-trace <trace.zip>`"],
                Table(("test", "status", "time", "error", "trace", "screenshot"), rows),
            )
        )

    if state.diagnoses:
        rows = [
            (
                d.test_id,
                d.category + (f" (model: {d.model_category})" if d.model_category else ""),
                f"{d.confidence:.2f}",
                "yes" if d.grounded else "no",
                _cut(d.root_cause),
                _cut(d.heal_blocked or ""),
            )
            for d in state.diagnoses
        ]
        s.append(
            Section(
                "Failure diagnoses",
                [],
                Table(("test", "category", "conf", "grounded", "root cause", "heal blocked"), rows),
            )
        )

    if state.assertion_patches:
        s.append(
            Section(
                "Repaired assertions",
                ["The page showed the expected state; only the check was wrong."],
                Table(
                    ("test", "old assertion", "new assertion", "snapshot shows", "approval"),
                    [
                        (a.test_id, old, new, proof, _who(state.heal_approval))
                        for a in state.assertion_patches
                        for old, new, proof in zip(a.old, a.new, a.proof, strict=True)
                    ],
                ),
            )
        )

    if state.patches or state.heal_failures:
        rows = [
            (
                p.test_id,
                p.element,
                p.old_locator,
                p.new_locator,
                p.strategy,
                f"{p.confidence:.2f}",
                ", ".join(f"{k}={v}" for k, v in p.rerun.items()) or "-",
                _who(state.heal_approval),
            )
            for p in state.patches
        ]
        lines = [
            f"Not healed: {f.test_id} at {f.stage}: {_cut(f.reason)}" for f in state.heal_failures
        ]
        s.append(
            Section(
                "Healing events",
                lines,
                Table(
                    (
                        "test",
                        "element",
                        "old locator",
                        "new locator",
                        "strategy",
                        "conf",
                        "re-run",
                        "approval",
                    ),
                    rows,
                ),
            )
        )

    if q:
        rows = [(k, f"{v:.2f}") for k, v in q.scores.items()]
        rows += [(k, str(v)) for k, v in q.counts.items()]
        s.append(
            Section("Quality", [f"- {f}" for f in q.findings], Table(("metric", "value"), rows))
        )

    integ: list[str] = []
    for f in state.seed_facts:
        integ.append(f"DB: user {f.username!r} exists={f.exists} locked={f.locked}")
    if state.defect_drafts:
        integ.append(
            f"Jira: {len(state.defect_drafts)} defect draft(s), {_who(state.defect_approval)}"
        )
    for d in state.filed_defects:
        integ.append(
            f"Jira: {d.key} {'created' if d.created else 'already filed'} ({d.fingerprint})"
            + (f", linked to {d.linked_to}" if d.linked_to else "")
        )
    if failures_accepted(state):
        integ.append(f"Failing tests approved as they are: {_who(state.failure_review)}")
    if state.failing_tests_approval:
        integ.append(f"Tests failing because of these bugs: {_who(state.failing_tests_approval)}")
    if state.commit_draft:
        integ.append(f"Git: commit on {state.commit_draft.branch}, {_who(state.commit_approval)}")
    if state.commit:
        integ.append(f"Git: committed {len(state.commit.files)} file(s) on {state.commit.branch}")
    if integ:
        s.append(Section("Integrations", integ))

    if state.usage:
        s.append(
            Section(
                "Model usage per agent",
                [
                    "Cache hit ratio = cached input / input tokens; n/a: the provider (Ollama) "
                    "doesn't report cached tokens."
                ],
                Table(
                    ("node", "prompt version", "calls", "input", "output", "cache hit", "cost"),
                    usage_rows(state, settings),
                ),
            )
        )
    if history:
        s.append(
            Section(
                "Prompt versions compared (all recorded runs)",
                [f"{len(history)} run(s) in {HISTORY_FILE}."],
                Table(
                    (
                        "agent",
                        "prompt version",
                        "runs",
                        "mean first-run pass rate",
                        "tokens per call",
                    ),
                    prompt_comparison(history),
                ),
            )
        )
    s.append(Section("Event trail", [f"{e.node}: {e.detail}" for e in state.events]))
    return s


# ---- renderers ----------------------------------------------------------------------------


def _md_cell(c: Cell) -> str:
    if isinstance(c, Link):
        return f"[{c.text}]({c.href.replace(' ', '%20')})"
    return c.replace("|", "\\|").replace("\n", " ")


def render_markdown(sections: Sequence[Section], title: str) -> str:
    out = [f"# {title}", ""]
    for sec in sections:
        out += [f"## {sec.title}", ""]
        out += [f"{line}  " for line in sec.lines]
        if sec.lines:
            out.append("")
        if sec.table and sec.table.rows:
            out.append("| " + " | ".join(sec.table.headers) + " |")
            out.append("|" + "---|" * len(sec.table.headers))
            out += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in sec.table.rows]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def _html_cell(c: Cell) -> str:
    if isinstance(c, Link):
        return f'<a href="{html.escape(c.href, quote=True)}">{html.escape(c.text)}</a>'
    return html.escape(c)


_CSS = (
    "body{font-family:system-ui,sans-serif;margin:2rem;max-width:80rem}"
    "table{border-collapse:collapse;margin:.5rem 0 1.5rem}"
    "th,td{border:1px solid #ccc;padding:.25rem .5rem;text-align:left;vertical-align:top}"
    "th{background:#f3f3f3}"
)


def render_html(sections: Sequence[Section], title: str) -> str:
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{html.escape(title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
    ]
    for sec in sections:
        out.append(f"<h2>{html.escape(sec.title)}</h2>")
        out += [f"<p>{html.escape(line)}</p>" for line in sec.lines]
        if sec.table and sec.table.rows:
            head = "".join(f"<th>{html.escape(h)}</th>" for h in sec.table.headers)
            body = "".join(
                "<tr>" + "".join(f"<td>{_html_cell(c)}</td>" for c in row) + "</tr>"
                for row in sec.table.rows
            )
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def write_report(
    state: WorkflowState, settings: EngineConfig, folder: Path, *, record: bool = True
) -> tuple[Path, Path]:
    """report.md + report.html in the run folder; the run is appended to the history first,
    so the comparison includes it."""
    if record:
        append_history(settings.reports_dir, run_summary(state))
    sections = build_sections(state, settings, read_history(settings.reports_dir))
    title = f"agentic-qa report: {state.story_id}"
    folder.mkdir(parents=True, exist_ok=True)
    md, page = folder / "report.md", folder / "report.html"
    if state.plan is not None:  # --execute <run-id> reloads it (execution/load.py)
        plan_json = state.plan.model_dump_json(indent=2)
        (folder / "plan.json").write_text(plan_json + "\n", encoding="utf-8")
    if state.change_plan is not None:  # the reviewed plan, next to the tests it shaped
        plan_json = state.change_plan.model_dump_json(indent=2)
        (folder / "change_plan.json").write_text(plan_json + "\n", encoding="utf-8")
        (folder / "change_plan.md").write_text(
            change_plan_markdown(state.change_plan), encoding="utf-8"
        )
    if state.repo_changes is not None:  # the reviewed diff, written or not
        (folder / "repo_changes.diff").write_text(state.repo_changes.diff, encoding="utf-8")
    md.write_text(render_markdown(sections, title), encoding="utf-8")
    page.write_text(render_html(sections, title), encoding="utf-8")
    return md, page
