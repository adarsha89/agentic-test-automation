"""Quality Evaluation Agent (Step 10, D55): measure one run, in code. No model.

The levels of requirements.md "AI testing opportunities" that ONE run can measure:
1 requirement understanding   criteria count, blocking questions left
2 scenario completeness       criteria covered by >= 1 scenario
3 script correctness          scenarios with an approved spec (the gate passed)
5 execution success           pass rate of the last run
6 failure classification      diagnosed / failed, grounded, guarded by code
7 self-healing                heal success rate, product bugs healed (must be 0),
                              healed tests that passed in run N+1
LLM-judged quality (is a criterion faithful to the story? is a scenario set complete?) is
measured OFFLINE by the DeepEval suite in evaluation/ (D56), never inside a run: a judge
must not decide what a run did.
"""

from agentic_qa.graph import Node, Update
from agentic_qa.state import NodeEvent, QualityReport, WorkflowState

NODE = "evaluation"


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def evaluate(state: WorkflowState) -> QualityReport:
    scores: dict[str, float | None] = {}
    counts: dict[str, int] = {}
    findings: list[str] = []

    req = state.requirement
    if req is not None:
        counts["criteria"] = len(req.acceptance_criteria)
        counts["blocking_questions_open"] = len(req.blocking_questions) if state.plan is None else 0
    if state.plan is not None and req is not None:
        covered = state.plan.coverage()
        ids = [c.id for c in req.acceptance_criteria]
        missing = [c for c in ids if c not in covered]
        scores["criteria_coverage"] = _rate(len(ids) - len(missing), len(ids))
        counts["scenarios"] = len(state.plan.scenarios)
        if missing:
            findings.append(f"criteria without a scenario: {', '.join(missing)}")
    if state.plan is not None and state.scripts:
        scripted = {sid for s in state.scripts for sid in s.scenario_ids}
        ids = [s.id for s in state.plan.scenarios]
        scores["scenario_traceability"] = _rate(sum(i in scripted for i in ids), len(ids))
        counts["scripts"] = len(state.scripts)
        counts["page_objects"] = len(state.pages)

    run = state.execution
    if run is not None:
        passed = sum(o.status == "passed" for o in run.outcomes)
        scores["pass_rate"] = _rate(passed, len(run.outcomes))
        counts["runs"] = run.run_number
        counts["tests"] = len(run.outcomes)
        counts["failed"] = len(run.failed)
        for o in run.failed:
            findings.append(f"{o.test_id} {o.status} in run {run.run_number}")

    if state.diagnoses:
        d = state.diagnoses
        failed_ids = {o.test_id for o in run.failed} if run else set()
        scores["diagnosis_coverage"] = _rate(
            sum(x.test_id in failed_ids for x in d), len(failed_ids)
        )
        scores["diagnosis_grounded"] = _rate(sum(x.grounded for x in d), len(d))
        counts["diagnoses"] = len(d)
        counts["guarded"] = sum(x.model_category is not None for x in d)
        counts["product_bugs"] = sum(x.category == "product_bug" for x in d)
        for x in d:
            if x.category == "product_bug":
                findings.append(f"{x.test_id}: likely product bug: {x.root_cause[:160]}")

    tried = [f for f in state.heal_failures if f.stage != "duplicate"]
    made = [p.test_id for p in state.patches] + [a.test_id for a in state.assertion_patches]
    if made or tried:
        scores["heal_success"] = _rate(len(made), len(made) + len(tried))
        counts["patches"] = len(made)
        counts["heals_not_made"] = len(tried)
        # requirements.md §3: never mask a product bug. By construction 0; measured anyway.
        bugs = {x.test_id for x in state.diagnoses if not x.healable}
        counts["product_bugs_healed"] = sum(t in bugs for t in made)
        approved = state.heal_approval is not None and state.heal_approval.approved
        counts["heals_approved"] = len(made) if approved else 0
        if approved and run is not None and run.run_number > 1:
            after = {o.test_id: o.status for o in run.outcomes}
            scores["healed_tests_pass"] = _rate(
                sum(after.get(t) == "passed" for t in made), len(made)
            )
        for p in state.patches:
            findings.append(
                f"heal {p.element}: {p.old_locator} -> {p.new_locator} "
                f"(conf {p.confidence}, {'approved' if approved else 'not approved'})"
            )
        for a in state.assertion_patches:
            findings.append(
                f"assertion {a.spec_path}: {'; '.join(a.old)} -> {'; '.join(a.new)} "
                f"({'approved' if approved else 'not approved'})"
            )
        for f in tried:
            findings.append(f"not healed {f.test_id} at {f.stage}: {f.reason[:160]}")

    counts["model_calls"] = len(state.usage)
    counts["input_tokens"] = sum(u.input_tokens for u in state.usage)
    counts["output_tokens"] = sum(u.output_tokens for u in state.usage)

    kept = {k: v for k, v in scores.items() if v is not None}
    summary = " ".join(f"{k}={v:.2f}" for k, v in kept.items()) or "nothing to measure"
    return QualityReport(scores=kept, summary=summary, counts=counts, findings=tuple(findings))


def make_evaluation_node() -> Node:
    def evaluation(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        report = evaluate(state)
        return {"quality": report, "events": [NodeEvent(node=NODE, detail=report.summary)]}

    return evaluation
