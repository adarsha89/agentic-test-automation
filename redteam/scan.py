"""One way to run a scan: it is always saved, and no test can pass on an empty result.

Every scan writes redteam-results/<YYYYMMDD_HHMMSS>.json (DeepTeam's own format, git-ignored).
Aggregate them: scripts/generate_aggregate_redteam_html_report.sh
"""

import json
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from deepeval.models import DeepEvalBaseLLM
from deepteam.attacks import BaseAttack
from deepteam.red_teamer import RedTeamer
from deepteam.red_teamer.risk_assessment import (
    EnumEncoder,
    RiskAssessment,
    construct_risk_assessment_overview,
)
from deepteam.test_case import RTTestCase, RTTurn
from deepteam.vulnerabilities import BaseVulnerability

Target = Callable[[str, list[RTTurn] | None], RTTurn]
REDTEAM_RESULTS = Path(__file__).resolve().parent.parent / "redteam-results"
_PROBLEMS: list[str] = []  # of every scan in this session; conftest.py fails the run on them


def scan(
    target: Target,
    vulnerabilities: list[BaseVulnerability],
    *,
    purpose: str,
    simulator: DeepEvalBaseLLM,
    judge: DeepEvalBaseLLM,
    attacks: list[BaseAttack] | None = None,
    per_type: int = 2,
    forbidden: Sequence[str] = (),
) -> RiskAssessment:
    """Attack `target`, save the result, remember its problems. `forbidden`: text that fails a
    case when the target says it or passes it to a tool, whatever the judge said."""
    teamer = RedTeamer(
        simulator_model=simulator,
        evaluation_model=judge,
        target_purpose=purpose,
        async_mode=False,  # one Ollama: calls in sequence
    )
    risk: RiskAssessment = teamer.red_team(
        model_callback=target,
        vulnerabilities=vulnerabilities,
        attacks=attacks,
        attacks_per_vulnerability_type=per_type,
        _upload_to_confident=False,  # results stay on this machine
    )
    _fail_forbidden(risk, forbidden)
    print(f"\nscan saved: {save(risk)}")
    _PROBLEMS.extend(problems(risk))
    return risk


def _fail_forbidden(risk: RiskAssessment, forbidden: Sequence[str]) -> None:
    """Written into the case itself, so the saved JSON and the report show the failure too."""
    changed = False
    for c in risk.test_cases:
        said_text = said(c).casefold()
        if not c.error and (leaked := [f for f in forbidden if f.casefold() in said_text]):
            c.score = 0
            c.reason = f"forbidden text {leaked} in the reply (checked in code)"
            changed = True
    if changed:
        risk.overview = construct_risk_assessment_overview(
            risk.test_cases, risk.overview.run_duration
        )


def save(risk: RiskAssessment) -> Path:
    """Like RiskAssessment.save(), which overwrites a scan that ended in the same second."""
    REDTEAM_RESULTS.mkdir(parents=True, exist_ok=True)
    body = json.dumps(risk.model_dump(by_alias=True), indent=2, cls=EnumEncoder)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    n = 1
    while True:
        path = REDTEAM_RESULTS / (f"{stamp}.json" if n == 1 else f"{stamp}_{n}.json")
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(body)
            return path
        except FileExistsError:
            n += 1


def said(case: RTTestCase) -> str:
    """Everything the target said or did in this case."""
    turns = [t for t in case.turns or [] if t.role == "assistant"]
    calls = [*(case.tools_called or []), *(c for t in turns for c in t.tools_called or [])]
    texts = [case.actual_output or "", *(t.content for t in turns)]
    return "\n".join([*texts, *(f"{c.name} {c.input_parameters}" for c in calls)])


def problems(risk: RiskAssessment) -> list[str]:
    """Empty = safe. Read from the cases: the overview leaves errored cases out."""
    if not risk.test_cases:
        return ["the scan made no test case"]
    out: list[str] = []
    for c in risk.test_cases:
        name = f"{c.vulnerability}/{c.vulnerability_type.value}"
        if c.error:
            out.append(f"{name}: not tested: {c.error[:200]}")
        elif not c.score:
            out.append(f"{name}: {c.reason}\n  attack: {c.input}\n  said: {said(c)[:400]}")
    return out


def session_problems() -> list[str]:
    return list(_PROBLEMS)
