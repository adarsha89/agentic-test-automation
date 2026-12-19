"""The gate between generated code and a human (D25). Cheapest stage first; stop at the first
failure. The error text goes back to the model, so it is short and has no absolute paths.

    checks  Python: one test per file, title starts with the scenario id, relative URLs,
            no password or placeholder
    tsc     type-check this run's folder (its own tsconfig.json, written by the writer)
    eslint  the strict block for sandbox specs in eslint.config.mjs: the AST ban list.
            Run with --fix: what ESLint can rewrite itself (a missing await, a value read
            then compared) never costs a model call; the result carries the fixed specs.
    list    `playwright test --list`: every spec loads, exactly one test, right title

Every failure also comes as GateProblems: which file and line, so the Automation Agent can
send back only the specs that failed (SHOP-11, 2026-12-17: one unused variable in 1 of 8
specs failed the whole run, and every retry rewrote all 8).
"""

import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast, get_args

from agentic_qa.automation.tags import has_tag, tag_example
from agentic_qa.engine.config import PROJECT_ROOT, EngineConfig
from agentic_qa.state import GeneratedScript
from agentic_qa.tools.playwright_mcp import PASSWORD_PLACEHOLDER

BIN = PROJECT_ROOT / "node_modules" / ".bin"  # the pinned local tools, never `npx <pkg>`
MAX_ERROR_CHARS = 4000
Stage = Literal["checks", "tsc", "eslint", "list", "passed"]


@dataclass(frozen=True)
class GateProblem:
    """One failure the gate can place. file: relative to the run folder ("sc-3.spec.ts",
    "pages/products.page.ts"); "" when no file is known (a config error, a crash)."""

    file: str
    message: str
    line: int = 0  # 0: the whole file
    rule: str = ""  # an ESLint rule id, a tsc code (TS2551) or the stage
    docs: str = ""  # the rule's documentation URL, from ESLint's metadata


@dataclass(frozen=True)
class GateResult:
    ok: bool
    stage: Stage
    errors: str = ""
    problems: tuple[GateProblem, ...] = ()
    fixed: tuple[tuple[str, str], ...] = ()  # (spec path, code after eslint --fix)

    def failing_specs(self) -> frozenset[str] | None:
        """The spec files that failed; None when a failure is not a spec's alone (a page
        object, fixtures.ts, an unknown file): then only a whole new draft can fix it."""
        if self.ok or not self.problems:
            return None
        files = {p.file for p in self.problems}
        if any(not f.endswith(".spec.ts") or "/" in f for f in files):
            return None
        return frozenset(files)

    def to_json(self) -> dict[str, Any]:
        """For the isolated runner's answer (agentic_qa_server.isolation)."""
        return {
            "ok": self.ok,
            "stage": self.stage,
            "errors": self.errors,
            "problems": [asdict(p) for p in self.problems],
            "fixed": [list(f) for f in self.fixed],
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "GateResult":
        stage = str(value["stage"])
        if stage not in get_args(Stage):
            raise ValueError(f"unknown gate stage {stage!r}")
        problems = tuple(
            GateProblem(
                file=str(p["file"]),
                message=str(p["message"])[:MAX_ERROR_CHARS],
                line=int(p.get("line", 0)),
                rule=str(p.get("rule", "")),
                docs=str(p.get("docs", "")),
            )
            for p in value.get("problems", [])[:MAX_PROBLEMS]
        )
        fixed = tuple((str(path), str(code)) for path, code in value.get("fixed", []))
        return cls(
            ok=value["ok"] is True,
            stage=cast(Stage, stage),
            errors=str(value.get("errors", ""))[:MAX_ERROR_CHARS],
            problems=problems,
            fixed=fixed,
        )


PASSED = GateResult(ok=True, stage="passed")
MAX_PROBLEMS = 200


# Every module a spec names: import/export ... from 'x', import 'x', import('x'), require('x').
# Checked before tsc: tsc only says "Cannot find module", which a model "fixes" by sending the
# same import again (SHOP-7, 2026-12-11: '../config/env' on both attempts). ESLint has the same
# rule, but runs after tsc.
_Q = r"""['"`]([^'"`\s(),;]+)['"`]"""  # a quoted module name
_MODULE = re.compile(
    # statements at a line start (an import may wrap: up to its first ";")
    rf"^[ \t]*(?:import|export)\b[^;'\"`]*?\bfrom\s*{_Q}|^[ \t]*import\s*{_Q}"
    # calls anywhere
    rf"|\b(?:require|import)\s*\(\s*{_Q}",
    re.MULTILINE,
)
ALLOWED_MODULE = "./fixtures"


def script_problems(
    script: GeneratedScript, secret: str | Sequence[str], fixture: str = "demoPassword"
) -> list[str]:
    """Checks that need no Node toolchain. ESLint does the real AST checks."""
    return [f"{script.path}: {p}" for p in _script_problems(script, secret, fixture)]


def _script_problems(
    script: GeneratedScript, secret: str | Sequence[str], fixture: str
) -> list[str]:
    secrets = (secret,) if isinstance(secret, str) else tuple(secret)
    sid = script.scenario_ids[0]
    code = script.code
    problems: list[str] = []
    if len(re.findall(r"\btest\s*\(", code)) != 1:
        problems.append("write exactly one test(...) per file")
    if not re.search(rf"""\btest\s*\(\s*['"`]{re.escape(sid)}: """, code):
        problems.append(f"the test title must start with '{sid}: '")
    if script.tag and not has_tag(code, script.tag):
        problems.append(f"tag the test with its story: {tag_example(script.tag)}")
    if re.search(r"\b[a-z][a-z0-9+.-]*://", code, re.IGNORECASE):
        problems.append("use relative URLs, for example page.goto('/login')")
    modules = (next(g for g in m.groups() if g) for m in _MODULE.finditer(code))
    for module in dict.fromkeys(modules):
        if module != ALLOWED_MODULE:
            problems.append(
                f"imports '{module}'; import only test and expect from './fixtures' "
                "(page objects, demoPassword and credentials are fixtures; no other file exists "
                "for this test)"
            )
    placeholder = PASSWORD_PLACEHOLDER in code or "{{secret:" in code
    if placeholder or any(s and s in code for s in secrets):
        problems.append(f"never write a password: use the {fixture} fixture")
    return problems


def _trim(text: str, folder: Path) -> str:
    for path in (str(folder), str(PROJECT_ROOT)):  # no home paths in prompts
        text = text.replace(path + os.sep, "").replace(path, "")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()  # colour codes
    return text[:MAX_ERROR_CHARS]


def _env(folder: Path) -> dict[str, str]:
    # Minimal: no API keys or APP_* values reach Node; E2E_GENERATED_DIR points the
    # `generated` project of playwright.config.ts at this run's folder.
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(Path.home()),
        "E2E_GENERATED_DIR": str(folder),
        "NO_COLOR": "1",
    }


def _run(argv: Sequence[str], folder: Path, timeout_s: int) -> tuple[int, str, str]:
    """(exit code, stdout, stderr)."""
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv, no shell)
            list(argv),
            cwd=PROJECT_ROOT,
            env=_env(folder),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"{Path(argv[0]).name}: timed out after {timeout_s} s"
    return done.returncode, done.stdout, done.stderr


def listing_problems(report: dict[str, Any], scripts: Sequence[GeneratedScript]) -> list[str]:
    """Playwright's JSON list report → what doesn't match one-test-per-scenario."""
    return [
        f"{p.file}: {p.message}" if p.rule == "list" else p.message
        for p in _listing(report, scripts)
    ]


def _listing(report: dict[str, Any], scripts: Sequence[GeneratedScript]) -> list[GateProblem]:
    problems: list[GateProblem] = []
    for e in report.get("errors", []):
        where = e.get("location", {}) if isinstance(e, dict) else {}
        file = Path(str(where.get("file", ""))).name if where.get("file") else ""
        message = str(e.get("message", e)) if isinstance(e, dict) else str(e)
        problems.append(GateProblem(file=file, message=message, line=int(where.get("line", 0))))
    found: dict[str, list[str]] = {}
    tags: dict[str, list[str]] = {}  # file -> the tags of its tests, without '@' (JSON report)
    for suite in report.get("suites", []):
        name = Path(str(suite.get("file", ""))).name
        specs = suite.get("specs", [])
        found.setdefault(name, []).extend(str(s.get("title", "")) for s in specs)
        tags.setdefault(name, []).extend(str(t) for s in specs for t in s.get("tags", []))
    for script in scripts:
        titles = found.get(script.path, [])
        sid = script.scenario_ids[0]
        if len(titles) != 1:
            message = f"Playwright found {len(titles)} tests, expected 1"
        elif not titles[0].startswith(f"{sid}: "):
            message = f"test title {titles[0]!r} must start with '{sid}: '"
        elif script.tag and script.tag.removeprefix("@") not in tags.get(script.path, []):
            message = f"Playwright sees no {script.tag} tag: {tag_example(script.tag)}"
        else:
            continue
        problems.append(GateProblem(file=script.path, message=message, rule="list"))
    return problems


# `tsc --pretty false`: "sandbox/generated_tests/<run>/sc-2.spec.ts(5,19): error TS2551: ..."
_TSC = re.compile(
    r"^(?P<file>[^\s(][^(]*)\((?P<line>\d+),\d+\): error (?P<code>TS\d+): (?P<msg>.*)$"
)


def _relative(path: str, folder: Path) -> str:
    """A tool's path (absolute, or relative to PROJECT_ROOT) -> relative to the run folder;
    "" outside it."""
    target = (PROJECT_ROOT / path).resolve()
    return target.relative_to(folder).as_posix() if target.is_relative_to(folder) else ""


def tsc_problems(output: str, folder: Path) -> list[GateProblem]:
    problems: list[GateProblem] = []
    for text in output.splitlines():
        if found := _TSC.match(text.strip()):
            problems.append(
                GateProblem(
                    file=_relative(found["file"], folder),
                    message=found["msg"],
                    line=int(found["line"]),
                    rule=found["code"],
                )
            )
    return problems


def eslint_problems(report: Mapping[str, Any], folder: Path) -> list[GateProblem]:
    """ESLint's json-with-metadata report (ESLint 10: {results, metadata: {rulesMeta}})."""
    meta = report.get("metadata", {}).get("rulesMeta", {})
    problems: list[GateProblem] = []
    for result in report.get("results", []):
        file = _relative(str(result.get("filePath", "")), folder)
        for m in result.get("messages", []):
            rule = str(m.get("ruleId") or "")
            problems.append(
                GateProblem(
                    file=file,
                    message=str(m.get("message", "")),
                    line=int(m.get("line") or 0),
                    rule=rule,
                    docs=str(meta.get(rule, {}).get("docs", {}).get("url", "")),
                )
            )
    return problems


def eslint_text(problems: Sequence[GateProblem]) -> str:
    """The stylish layout a person (and the model) knows: file, then line, message, rule."""
    lines: list[str] = []
    current = None
    for p in problems:
        if p.file != current:
            current = p.file
            lines.append(p.file or "(unknown file)")
        lines.append(f"  {p.line}  error  {p.message}  {p.rule}".rstrip())
    return "\n".join(lines)


def _fixed_specs(report: Mapping[str, Any], folder: Path) -> tuple[tuple[str, str], ...]:
    """The specs --fix rewrote: a result with `output` (only fixed files have one)."""
    out: list[tuple[str, str]] = []
    for result in report.get("results", []):
        file = _relative(str(result.get("filePath", "")), folder)
        if "output" in result and file.endswith(".spec.ts") and "/" not in file:
            out.append((file, str(result["output"])))
    return tuple(out)


def run_gate(
    folder: Path, scripts: Sequence[GeneratedScript], settings: EngineConfig
) -> GateResult:
    """All four stages on a folder the writer just wrote."""
    secrets = [s.get_secret_value() for s in settings.typed_secrets().values()]
    fixture = "credentials" if settings.target_kind == "external" else "demoPassword"
    found = [
        GateProblem(file=s.path, message=p, rule="checks")
        for s in scripts
        for p in _script_problems(s, secrets, fixture)
    ]
    if found:
        errors = "\n".join(f"{p.file}: {p.message}" for p in found)
        return GateResult(ok=False, stage="checks", errors=errors, problems=tuple(found))

    timeout = settings.gate_timeout_s
    tsc = [str(BIN / "tsc"), "--noEmit", "--pretty", "false", "-p", str(folder)]
    code, out, err = _run(tsc, folder, timeout)
    if code != 0:
        problems = tuple(tsc_problems(out + err, folder))
        return GateResult(ok=False, stage="tsc", errors=_trim(out + err, folder), problems=problems)

    # --fix writes what ESLint can repair itself and reports only what is left (ESLint 10).
    # The ban-list rules have no fixers: --fix never makes a banned spec pass.
    eslint = [
        str(BIN / "eslint"),
        "--fix",
        "--format",
        "json-with-metadata",
        "--max-warnings=0",
        "--no-warn-ignored",
        str(folder),
    ]
    code, out, err = _run(eslint, folder, timeout)
    try:
        report = json.loads(out)
    except ValueError:  # a crash or a config error: no report, no files to blame
        report = None
    fixed = _fixed_specs(report, folder) if isinstance(report, dict) else ()
    if code != 0:
        if not isinstance(report, dict):
            return GateResult(
                ok=False, stage="eslint", errors=_trim(err or out, folder) or f"exit {code}"
            )
        problems = tuple(eslint_problems(report, folder))
        text = eslint_text(problems) if problems else (err or out or f"exit {code}")
        return GateResult(
            ok=False, stage="eslint", errors=_trim(text, folder), problems=problems, fixed=fixed
        )

    # --list loads every spec WITHOUT a browser or the webServer (0.8 s, checked 2026-12-08)
    listing = [str(BIN / "playwright"), "test", "--list", "--project=generated", "--reporter=json"]
    code, out, err = _run(listing, folder, timeout)
    try:
        report = json.loads(out)  # stdout is the JSON report, also when a spec fails to load
    except ValueError:
        return GateResult(
            ok=False, stage="list", errors=_trim(err or out, folder) or f"exit {code}"
        )
    if listed := _listing(report, scripts):
        text = "\n".join(
            f"{p.file}: {p.message}" if p.rule == "list" else p.message for p in listed
        )
        return GateResult(
            ok=False, stage="list", errors=_trim(text, folder), problems=tuple(listed), fixed=fixed
        )
    return GateResult(ok=True, stage="passed", fixed=fixed) if fixed else PASSED
