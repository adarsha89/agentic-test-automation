"""Aggregate DeepEval test run JSONs (eval-results/test_run_*.json) into one HTML report.

Usage:
    uv run python -m utils.generate_report                                  # every eval-results/test_run_*.json
    uv run python -m utils.generate_report <dir|run.json>... [-o out.html] [--latest N]

Reads single-turn (`testCases`) and conversational (`conversationalTestCases`) cases from every run.
A metric marked `flaky` is report only (evaluation/judge.py): it never decides pass or fail.
A run whose cases are identical to an earlier file's is listed but its cases are not counted again:
under `deepeval test run`, `evals_iterator()` and the CLI both save the same run.
"""

from __future__ import annotations

import argparse
import contextlib
import html
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "eval-results"
DEFAULT_OUTPUT = DEFAULT_DIR / "html" / "deepeval_report.html"


def get(obj: Any, *keys: str, default: Any = None) -> Any:
    """Read the first matching field from multiple schema variants."""
    if not isinstance(obj, dict):
        return default
    for key in keys:
        if key in obj and obj[key] is not None:
            return obj[key]
    return default


def pretty(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False)
    return str(value)


def esc(value: Any) -> str:
    return html.escape(pretty(value))


def passed_case(case: dict[str, Any]) -> bool:
    return bool(get(case, "success", "passed", default=False))


# ---------- load ----------


@dataclass
class Run:
    name: str
    started: datetime | None
    duration: float | None
    hyperparameters: dict[str, Any] | None
    cases: list[dict[str, Any]]  # every case in the file, each tagged with _run and _kind
    duplicate_of: str | None = None


def _started(path: Path) -> datetime | None:
    stamp = path.stem.removeprefix("test_run_")[:15]  # test_run_YYYYMMDD_HHMMSS[_N]
    try:
        return datetime.strptime(stamp, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def load_run(path: Path) -> Run:
    raw = json.loads(path.read_text(encoding="utf-8"))
    run = get(raw, "testRunData", "test_run_data", default=raw)  # some exports wrap the run
    cases: list[dict[str, Any]] = []
    for key, kind in (
        ("testCases", "single-turn"),
        ("test_cases", "single-turn"),
        ("conversationalTestCases", "conversational"),
        ("conversational_test_cases", "conversational"),
    ):
        for tc in get(run, key, default=[]) or []:
            cases.append({**tc, "_run": path.stem, "_kind": kind})
    return Run(
        path.stem,
        _started(path),
        get(run, "runDuration", "run_duration"),
        get(run, "hyperparameters"),
        cases,
    )


def collect_paths(inputs: list[str], latest: int | None) -> list[Path]:
    paths: list[Path] = []
    for item in inputs or [str(DEFAULT_DIR)]:
        p = Path(item)
        paths.extend(p.glob("test_run_*.json") if p.is_dir() else [p])
    paths = sorted({p.resolve() for p in paths if p.is_file()}, key=lambda p: p.name)
    return paths[-latest:] if latest else paths


def _fingerprint(cases: list[dict[str, Any]]) -> str:
    return json.dumps(
        [{k: v for k, v in c.items() if k != "_run"} for c in cases], sort_keys=True, default=str
    )


def mark_duplicates(runs: list[Run]) -> None:
    seen: dict[str, str] = {}
    for r in runs:
        fp = _fingerprint(r.cases)
        if r.cases and fp in seen:
            r.duplicate_of = seen[fp]
        else:
            seen.setdefault(fp, r.name)


# ---------- html ----------


def _metric_rows(metrics: list[dict[str, Any]]) -> str:
    return "".join(
        f"""
        <tr>
            <td>{esc(get(m, "name", "metric", "metricName", default="Unknown Metric"))}</td>
            <td>{esc(get(m, "score"))}</td>
            <td>{esc(get(m, "threshold"))}</td>
            <td>{esc(get(m, "success", "passed"))}{" (report only)" if get(m, "flaky") else ""}</td>
            <td><pre>{esc(get(m, "error") or get(m, "reason", "evaluationReason"))}</pre></td>
        </tr>"""
        for m in metrics
    )


def _case_body(tc: dict[str, Any]) -> str:
    if tc["_kind"] == "conversational":
        turns = get(tc, "turns", default=[]) or []
        body = "".join(
            f"<div class='turn'><b>{esc(get(t, 'role'))}</b><pre>{esc(get(t, 'content'))}</pre>"
            + (
                f"<details class='sub'><summary>retrieval context</summary><pre>{esc(get(t, 'retrievalContext'))}</pre></details>"
                if get(t, "retrievalContext")
                else ""
            )
            + "</div>"
            for t in turns
        )
        return f"<h4>Conversation ({len(turns)} turns)</h4>{body or '<p>No turns recorded.</p>'}"
    return f"""
        <h4>Input</h4><pre>{esc(get(tc, "input"))}</pre>
        <h4>Actual Output</h4><pre>{esc(get(tc, "actualOutput", "actual_output"))}</pre>
        <h4>Expected Output</h4><pre>{esc(get(tc, "expectedOutput", "expected_output"))}</pre>
        <h4>Retrieval Context</h4><pre>{esc(get(tc, "retrievalContext", "retrieval_context"))}</pre>
        <h4>Context</h4><pre>{esc(get(tc, "context"))}</pre>
        <h4>Tools Called</h4><pre>{esc(get(tc, "toolsCalled", "tools_called"))}</pre>"""


def _case_html(index: int, tc: dict[str, Any]) -> str:
    status = "passed" if passed_case(tc) else "failed"
    name = get(tc, "name", "testCaseName", "test_case_name", default=f"Test Case {index}")
    raw = {k: v for k, v in tc.items() if not k.startswith("_")}
    return f"""
    <details class="case {status}" data-test="{html.escape(str(name))}">
        <summary>
            <span>{index}. {esc(name)} <span class="muted">· {esc(tc["_kind"])} · {esc(tc["_run"])}</span></span>
            <span class="status {status}">{status.upper()}</span>
        </summary>
        <div class="details">
            {_case_body(tc)}
            <h4>Metric Results</h4>
            <div class="table-wrap"><table>
                <thead><tr><th>Metric</th><th>Score</th><th>Threshold</th><th>Passed</th><th>Reason</th></tr></thead>
                <tbody>{_metric_rows(get(tc, "metricsData", "metrics_data", "metrics", default=[]) or [])}</tbody>
            </table></div>
            <details class="sub"><summary>Complete test case JSON</summary><pre>{esc(raw)}</pre></details>
        </div>
    </details>"""


def _runs_table(runs: list[Run]) -> str:
    rows = []
    for r in runs:
        passed = sum(passed_case(c) for c in r.cases)
        tests = ", ".join(sorted({str(get(c, "name", default="?")) for c in r.cases}))
        note = f"duplicate of {r.duplicate_of} — not counted" if r.duplicate_of else ""
        rows.append(f"""
            <tr class="{"dup" if r.duplicate_of else ""}">
                <td>{esc(r.started.strftime("%Y-%m-%d %H:%M:%S") if r.started else r.name)}</td>
                <td>{esc(tests)}</td>
                <td class="num">{len(r.cases)}</td>
                <td class="num">{passed}</td>
                <td class="num">{len(r.cases) - passed}</td>
                <td class="num">{"" if r.duration is None else f"{r.duration:.0f}s"}</td>
                <td class="muted">{esc(note) if note else ""}</td>
            </tr>""")
    return f"""
    <section class="card">
        <h2>Runs ({len(runs)})</h2>
        <div class="table-wrap"><table>
            <tr><th>Run</th><th>Tests</th><th>Cases</th><th>Passed</th><th>Failed</th><th>Duration</th><th></th></tr>
            {"".join(rows)}
        </table></div>
    </section>"""


def render_html(runs: list[Run], cases: list[dict[str, Any]]) -> str:
    total = len(cases)
    passed = sum(passed_case(tc) for tc in cases)
    failed = total - passed
    pass_rate = (passed / total * 100) if total else 0

    metric_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"scores": [], "passed": 0, "failed": 0, "report_only": 0}
    )
    for tc in cases:
        for m in get(tc, "metricsData", "metrics_data", "metrics", default=[]) or []:
            stats = metric_stats[get(m, "name", "metric", "metricName", default="Unknown Metric")]
            with contextlib.suppress(TypeError, ValueError):
                stats["scores"].append(float(get(m, "score")))
            ok = get(m, "success", "passed")
            if get(m, "flaky"):
                stats["report_only"] += 1
            elif ok is True:
                stats["passed"] += 1
            elif ok is False:
                stats["failed"] += 1

    metric_rows = "".join(
        f"""
        <tr>
            <td>{esc(name)}</td>
            <td>{f"{sum(s['scores']) / len(s['scores']):.3f}" if s["scores"] else "n/a"}</td>
            <td>{s["passed"]}</td>
            <td>{s["failed"]}</td>
            <td>{s["report_only"]}</td>
        </tr>"""
        for name, s in sorted(metric_stats.items())
    )

    test_names = sorted({str(get(tc, "name", default="?")) for tc in cases})
    test_options = "".join(
        f'<option value="{html.escape(n)}">{html.escape(n)}</option>' for n in test_names
    )
    span = [r.started for r in runs if r.started]
    when = f"{min(span):%Y-%m-%d %H:%M} → {max(span):%Y-%m-%d %H:%M}" if span else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>DeepEval Execution Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 30px; background: #f5f7fa; color: #263238; }}
        .container {{ max-width: 1400px; margin: auto; }}
        .card {{ background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; margin-bottom: 20px; }}
        .stat {{ background: white; padding: 20px; border-radius: 8px; }}
        .stat h2 {{ margin: 0; font-size: 30px; }}
        .muted {{ color: #78909c; font-size: 13px; }}
        table {{ width: 100%; border-collapse: collapse; background: white; }}
        th, td {{ padding: 12px; border: 1px solid #ddd; text-align: left; vertical-align: top; }}
        th {{ background: #edf1f5; }}
        .num {{ text-align: right; white-space: nowrap; }}
        tr.dup td {{ color: #90a4ae; }}
        details {{ background: white; border-radius: 8px; margin-bottom: 12px; }}
        details.case {{ border: 1px solid #e0e6eb; }}
        summary {{ padding: 16px; cursor: pointer; display: flex; justify-content: space-between; gap: 15px; }}
        details.sub summary {{ padding: 8px 0; display: list-item; }}
        .details {{ padding: 20px; }}
        .turn {{ margin-bottom: 10px; }}
        pre {{ background: #f1f3f5; padding: 14px; border-radius: 5px; white-space: pre-wrap;
               overflow-wrap: anywhere; max-height: 400px; overflow-y: auto; }}
        .status {{ font-weight: bold; }}
        .passed {{ color: #16834a; }}
        .failed {{ color: #d32f2f; }}
        .filters {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 15px; }}
        input, select {{ padding: 10px; border: 1px solid #ccc; border-radius: 5px; }}
        .table-wrap {{ overflow-x: auto; }}
        @media (max-width: 600px) {{ body {{ margin: 16px; }} }}
    </style>
</head>
<body>
<div class="container">
    <h1>DeepEval Execution Report</h1>
    <p class="muted">{len(runs)} run file(s) · {esc(when)} · generated {datetime.now().isoformat(timespec="seconds")}</p>

    <section class="stats">
        <div class="stat"><h2>{total}</h2>Test cases</div>
        <div class="stat"><h2 class="passed">{passed}</h2>Passed</div>
        <div class="stat"><h2 class="failed">{failed}</h2>Failed</div>
        <div class="stat"><h2>{pass_rate:.1f}%</h2>Pass rate</div>
    </section>

    <section class="card">
        <h2>Metric Summary</h2>
        <div class="table-wrap"><table>
            <tr><th>Metric</th><th>Average Score</th><th>Passed</th><th>Failed</th><th>Report only</th></tr>
            {metric_rows}
        </table></div>
    </section>

    {_runs_table(runs)}

    <section class="card">
        <h2>Test Cases</h2>
        <div class="filters">
            <input id="search" placeholder="Search test cases..." oninput="filterCases()">
            <select id="testFilter" onchange="filterCases()"><option value="all">All tests</option>{test_options}</select>
            <select id="statusFilter" onchange="filterCases()">
                <option value="all">All</option>
                <option value="passed">Passed</option>
                <option value="failed">Failed</option>
            </select>
        </div>
        {"".join(_case_html(i, tc) for i, tc in enumerate(cases, 1))}
    </section>
</div>
<script>
    function filterCases() {{
        const query = document.getElementById("search").value.toLowerCase();
        const status = document.getElementById("statusFilter").value;
        const test = document.getElementById("testFilter").value;
        document.querySelectorAll("details.case").forEach(item => {{
            const ok = item.innerText.toLowerCase().includes(query)
                && (status === "all" || item.classList.contains(status))
                && (test === "all" || item.dataset.test === test);
            item.style.display = ok ? "" : "none";
        }});
    }}
</script>
</body>
</html>
"""


# ---------- cli ----------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "inputs", nargs="*", help=f"result dirs or test_run JSON files (default {DEFAULT_DIR})"
    )
    ap.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--latest", type=int, help="only the N newest test_run files")
    args = ap.parse_args(argv)

    paths = collect_paths(args.inputs, args.latest)
    if not paths:
        print("No DeepEval test_run_*.json files found.", file=sys.stderr)
        return 1
    runs: list[Run] = []
    for p in paths:
        try:
            runs.append(load_run(p))
        except (json.JSONDecodeError, AttributeError, TypeError) as exc:
            print(f"skipping {p}: {exc}", file=sys.stderr)
    mark_duplicates(runs)
    cases = [c for r in runs if not r.duplicate_of for c in r.cases]

    passed = sum(passed_case(c) for c in cases)
    dups = sum(1 for r in runs if r.duplicate_of)
    print(
        f"DeepEval aggregate: {len(runs)} run file(s) ({dups} duplicate), {len(cases)} test case(s) — "
        f"{passed} passed / {len(cases) - passed} failed"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(runs, cases), encoding="utf-8")
    print(f"HTML report generated: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
