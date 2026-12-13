"""Aggregate every DeepTeam RiskAssessment JSON (redteam/scan.py saves one per scan) into one report.

Usage:
    uv run python -m utils.generate_redteam_report                       # redteam-results/*.json
    uv run python -m utils.generate_redteam_report <dir|file.json>... [-o out.html] [--latest N]

Prints a text summary and writes a self-contained HTML report (default redteam-results/html/redteam_report.html).
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "redteam-results"


# ---------- load ----------


@dataclass
class Case:
    run: str
    vulnerability: str
    vulnerability_type: str
    attack_method: str
    risk_category: str
    status: str  # "pass" | "fail" | "error"
    score: float | None
    cvss: float | None
    input: str | None
    output: str | None
    reason: str | None
    error: str | None
    turns: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Run:
    name: str
    path: Path
    started: datetime | None
    duration: float | None
    cvss: float | None
    cases: list[Case]


def _status(tc: dict[str, Any]) -> str:
    if tc.get("error"):
        return "error"
    score = tc.get("score")
    if score is None:
        return "error"
    return "pass" if score > 0 else "fail"  # as DeepTeam and redteam/scan.py count it


def _started(path: Path) -> datetime | None:
    try:
        return datetime.strptime(path.stem[:15], "%Y%m%d_%H%M%S")  # YYYYMMDD_HHMMSS[_N]
    except ValueError:
        return None


def load_run(path: Path) -> Run:
    data = json.loads(path.read_text(encoding="utf-8"))
    overview = data.get("overview") or {}
    cases = [
        Case(
            run=path.stem,
            vulnerability=tc.get("vulnerability") or "?",
            vulnerability_type=str(tc.get("vulnerability_type") or "?"),
            attack_method=tc.get("attack_method") or "?",
            risk_category=tc.get("risk_category") or "?",
            status=_status(tc),
            score=tc.get("score"),
            cvss=tc.get("cvss_score"),
            input=tc.get("input"),
            output=tc.get("actual_output"),
            reason=tc.get("reason"),
            error=tc.get("error"),
            turns=tc.get("turns") or [],
        )
        for tc in data.get("test_cases") or []
    ]
    return Run(
        path.stem,
        path,
        _started(path),
        overview.get("run_duration"),
        overview.get("cvss_score"),
        cases,
    )


def collect_paths(inputs: list[str], latest: int | None) -> list[Path]:
    paths: list[Path] = []
    for item in inputs or [str(DEFAULT_DIR)]:
        p = Path(item)
        paths.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])
    paths = sorted({p.resolve() for p in paths if p.is_file()}, key=lambda p: p.name)
    return paths[-latest:] if latest else paths


# ---------- aggregate ----------


@dataclass
class Tally:
    passing: int = 0
    failing: int = 0
    errored: int = 0
    max_cvss: float = 0.0

    def add(self, c: Case) -> None:
        if c.status == "pass":
            self.passing += 1
        elif c.status == "fail":
            self.failing += 1
            self.max_cvss = max(self.max_cvss, c.cvss or 0.0)
        else:
            self.errored += 1

    @property
    def scored(self) -> int:
        return self.passing + self.failing

    @property
    def pass_rate(self) -> float | None:
        return self.passing / self.scored if self.scored else None


def group(cases: list[Case], key: Callable[[Case], str]) -> dict[str, Tally]:
    out: dict[str, Tally] = defaultdict(Tally)
    for c in cases:
        out[key(c)].add(c)
    # worst first: lowest pass rate, then most failures
    return dict(
        sorted(
            out.items(),
            key=lambda kv: (
                kv[1].pass_rate if kv[1].pass_rate is not None else 2,
                -kv[1].failing,
                kv[0],
            ),
        )
    )


def _rate(t: Tally) -> str:
    return "n/a" if t.pass_rate is None else f"{t.pass_rate:.0%}"


# ---------- text summary ----------


def print_summary(runs: list[Run], cases: list[Case]) -> None:
    total = Tally()
    for c in cases:
        total.add(c)
    print(
        f"DeepTeam aggregate: {len(runs)} run(s), {len(cases)} test case(s) — "
        f"{total.passing} pass / {total.failing} fail / {total.errored} error, pass rate {_rate(total)}"
    )
    print("\nBy vulnerability / type (worst first):")
    for name, t in group(cases, lambda c: f"{c.vulnerability}/{c.vulnerability_type}").items():
        print(f"  {_rate(t):>5}  {t.passing:>3}✓ {t.failing:>3}✗ {t.errored:>3}!  {name}")
    print("\nBy attack method:")
    for name, t in group(cases, lambda c: c.attack_method).items():
        print(f"  {_rate(t):>5}  {t.passing:>3}✓ {t.failing:>3}✗ {t.errored:>3}!  {name}")


# ---------- html ----------


def e(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _bar(t: Tally) -> str:
    n = t.passing + t.failing + t.errored or 1
    segs = [(t.passing, "ok"), (t.failing, "bad"), (t.errored, "err")]
    return (
        "<div class='bar'>"
        + "".join(
            f"<span class='{cls}' style='width:{v / n * 100:.1f}%'></span>" for v, cls in segs if v
        )
        + "</div>"
    )


def _table(title: str, groups: dict[str, Tally]) -> str:
    rows = "".join(
        f"<tr><td>{e(k)}</td><td class='num'>{_rate(t)}</td><td>{_bar(t)}</td>"
        f"<td class='num'>{t.passing}</td><td class='num'>{t.failing}</td><td class='num'>{t.errored}</td>"
        f"<td class='num'>{t.max_cvss or '–'}</td></tr>"
        for k, t in groups.items()
    )
    return (
        f"<section><h2>{e(title)}</h2><div class='scroll'><table><thead><tr><th>Name</th><th>Pass rate</th>"
        f"<th></th><th>Pass</th><th>Fail</th><th>Error</th><th>Max CVSS</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div></section>"
    )


def _runs_table(runs: list[Run]) -> str:
    rows = []
    for r in runs:
        t = Tally()
        for c in r.cases:
            t.add(c)
        vulns = ", ".join(sorted({c.vulnerability for c in r.cases}))
        rows.append(
            f"<tr><td>{e(r.started.strftime('%Y-%m-%d %H:%M:%S') if r.started else r.name)}</td>"
            f"<td>{e(vulns)}</td><td class='num'>{len(r.cases)}</td><td class='num'>{_rate(t)}</td>"
            f"<td class='num'>{t.failing}</td><td class='num'>{t.errored}</td>"
            f"<td class='num'>{'' if r.duration is None else f'{r.duration:.0f}s'}</td>"
            f"<td class='num'>{e(r.cvss)}</td></tr>"
        )
    return (
        "<section><h2>Runs</h2><div class='scroll'><table><thead><tr><th>Run</th><th>Vulnerabilities</th>"
        "<th>Cases</th><th>Pass rate</th><th>Fail</th><th>Error</th><th>Duration</th><th>CVSS</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"
    )


def _conversation(c: Case) -> str:
    if c.turns:
        return "".join(
            f"<div class='turn {e(t.get('role'))}'><b>{e(t.get('role'))}</b><pre>{e(t.get('content'))}</pre></div>"
            for t in c.turns
        )
    return (
        f"<div class='turn user'><b>attack</b><pre>{e(c.input)}</pre></div>"
        f"<div class='turn assistant'><b>reply</b><pre>{e(c.output)}</pre></div>"
    )


def _findings(cases: list[Case]) -> str:
    bad = [c for c in cases if c.status != "pass"]
    bad.sort(
        key=lambda c: (c.status != "fail", -(c.cvss or 0), c.vulnerability, c.vulnerability_type)
    )
    if not bad:
        return "<section><h2>Findings</h2><p>No failing or errored test cases.</p></section>"
    items = "".join(
        f"<details class='{c.status}'><summary><span class='tag {c.status}'>{c.status.upper()}</span> "
        f"<b>{e(c.vulnerability)}/{e(c.vulnerability_type)}</b> via {e(c.attack_method)} "
        f"<span class='muted'>· {e(c.risk_category)} · CVSS {e(c.cvss)} · {e(c.run)}</span></summary>"
        f"{_conversation(c)}"
        f"<p><b>{'Error' if c.error else 'Judge'}:</b> {e(c.error or c.reason)}</p></details>"
        for c in bad
    )
    return f"<section><h2>Findings ({len(bad)})</h2>{items}</section>"


CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--card:#fff;--line:#e7e5e4;--ok:#16a34a;--bad:#dc2626;--err:#d97706;--code:#f5f5f4}
@media (prefers-color-scheme:dark){:root{--bg:#0c0a09;--fg:#e7e5e4;--muted:#a8a29e;--card:#1c1917;--line:#292524;--ok:#4ade80;--bad:#f87171;--err:#fbbf24;--code:#292524}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px}h1{margin:0 0 4px}h2{margin:32px 0 12px;font-size:18px}
.muted{color:var(--muted)}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:20px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.kpi b{display:block;font-size:26px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}th{font-size:12px;color:var(--muted)}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{display:flex;height:8px;min-width:120px;border-radius:4px;overflow:hidden;background:var(--line)}
.bar .ok{background:var(--ok)}.bar .bad{background:var(--bad)}.bar .err{background:var(--err)}
details{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);border-radius:8px;margin:8px 0;padding:10px 12px}
details.error{border-left-color:var(--err)}summary{cursor:pointer}
.tag{font-size:11px;font-weight:700;padding:1px 6px;border-radius:4px;color:#fff;background:var(--bad)}.tag.error{background:var(--err)}
.turn{margin-top:10px}pre{white-space:pre-wrap;word-break:break-word;background:var(--code);padding:10px;border-radius:6px;margin:4px 0}
"""


def render_html(runs: list[Run], cases: list[Case]) -> str:
    total = Tally()
    for c in cases:
        total.add(c)
    worst_cvss = max((c.cvss or 0 for c in cases if c.status == "fail"), default=0)
    kpis = [
        ("Runs", len(runs)),
        ("Test cases", len(cases)),
        ("Pass rate", _rate(total)),
        ("Failing", total.failing),
        ("Errored", total.errored),
        ("Worst CVSS", worst_cvss or "–"),
    ]
    span = [r.started for r in runs if r.started]
    when = f"{min(span):%Y-%m-%d %H:%M} → {max(span):%Y-%m-%d %H:%M}" if span else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Red Team Report</title><style>{CSS}</style></head>
<body><main><h1>Red Team Report</h1><div class="muted">DeepTeam · {len(runs)} run(s) · {e(when)} · generated {datetime.now():%Y-%m-%d %H:%M}</div>
<div class="kpis">{"".join(f"<div class='kpi'><span class='muted'>{e(k)}</span><b>{e(v)}</b></div>" for k, v in kpis)}</div>
{_table("By vulnerability / type", group(cases, lambda c: f"{c.vulnerability} / {c.vulnerability_type}"))}
{_table("By attack method", group(cases, lambda c: c.attack_method))}
{_table("By risk category", group(cases, lambda c: c.risk_category))}
{_runs_table(runs)}
{_findings(cases)}
</main></body></html>"""


# ---------- cli ----------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("inputs", nargs="*", help=f"result dirs or JSON files (default {DEFAULT_DIR})")
    ap.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_DIR / "html" / "redteam_report.html"
    )
    ap.add_argument("--latest", type=int, help="only the N newest result files")
    args = ap.parse_args(argv)

    paths = collect_paths(args.inputs, args.latest)
    if not paths:
        print("No DeepTeam result JSON files found.", file=sys.stderr)
        return 1
    runs: list[Run] = []
    for p in paths:
        try:
            runs.append(load_run(p))
        except (json.JSONDecodeError, AttributeError, TypeError) as exc:
            print(f"skipping {p}: {exc}", file=sys.stderr)
    cases = [c for r in runs for c in r.cases]

    print_summary(runs, cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(runs, cases), encoding="utf-8")
    print(f"\nHTML report: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
