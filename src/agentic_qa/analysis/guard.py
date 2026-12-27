"""Checks on a model's diagnosis, in code (rules 2 and 4). No model here.

- grounding (D36): every evidence line must be a quote from what the model was shown
- the product-bug guard (D34): an element that was FOUND but showed another value is never
  healable; the app is wrong until a human says otherwise
- the role guard: the test waits for a role that is nowhere on the page at failure (e.g. an
  error alert on a page where the user got logged in): never healable, whatever the model
  says (found 2026-12-08: qwen2.5 called the locked-user product bug a locator_issue)
- the drift fact (P8-1): between the two healable locator classes, code decides from the
  old pages: the locator matched when the test was written -> ui_drift, it never did ->
  locator_issue. It never moves a diagnosis into or out of the healable set.
- the data fact (Step 11c, D64): a POSITIVE scenario logs in as a user that the seed data
  doesn't have -> test_data (the test is wrong, not the app). Never into the healable set.
- the assertion fact (D99): the snapshot at the failure shows the expected state -> script_logic
- the story fact (SHOP-20, 2026-12-17): the test checks a value its scenario expects (or the
  writer reported that the page contradicts it) and the app showed another -> product_bug.
  The app or the story is wrong, not the test: never script_logic, test_data or healed.
"""

import json
import re
from collections.abc import Sequence

from agentic_qa.analysis.facts import FailureFacts
from agentic_qa.state import HEALABLE, ExpectationMismatch, FailureDiagnosis, SeedFact

MIN_QUOTE_CHARS = 4  # "a" or "the" is in every text: too short to prove anything
UNGROUNDED_MAX_CONFIDENCE = 0.3  # below any healing threshold Step 9 will use
GUARD_NOTE = " [guard: the element was found but showed a different value: not healable]"
_SAME_QUOTE = str.maketrans({'"': "'", "“": "'", "”": "'", "‘": "'", "’": "'"})


def _norm(text: str) -> str:
    """Whitespace collapsed; ' and " (and curly quotes) treated alike: a model re-quotes
    `button "Sign in"` as `button 'Sign in'` (recorded 2026-12-08), which is still a quote."""
    return " ".join(text.translate(_SAME_QUOTE).split())


def ungrounded(evidence: Sequence[str], shown: str) -> list[str]:
    """The evidence lines that are NOT exact (normalised) quotes of `shown`: the run data the
    model was given (agents.failure_analysis.facts_message), nothing else."""
    haystack = _norm(shown)
    bad: list[str] = []
    for line in evidence:
        quote = _norm(line).strip("'`").strip()  # a model often wraps a quote in quotes
        if len(quote) < MIN_QUOTE_CHARS or quote not in haystack:
            bad.append(line)
    return bad


def apply_guard(d: FailureDiagnosis) -> FailureDiagnosis:
    """value_mismatch + a healable category -> product_bug (keeps what the model said)."""
    if d.signal == "value_mismatch" and d.category in HEALABLE:
        return d.model_copy(
            update={
                "category": "product_bug",
                "model_category": d.category,
                "root_cause": d.root_cause + GUARD_NOTE,
            }
        )
    return d


# Playwright's "Expected: \"$5.99\"" / "Expected string: \"…\"" line (a JSON string)
_EXPECTED = re.compile(r'^\s*Expected(?: string)?:\s+("(?:[^"\\\n]|\\.)*")\s*$', re.M)


def expected_values(error: str) -> list[str]:
    values: list[str] = []
    for m in _EXPECTED.finditer(error):
        try:
            values.append(str(json.loads(m.group(1))))
        except ValueError:
            continue
    return [v for v in values if v.strip()]


def story_guard(
    d: FailureDiagnosis, facts: FailureFacts, mismatches: Sequence[ExpectationMismatch] = ()
) -> FailureDiagnosis:
    """A value the story asks for, and the app showed another -> product_bug (keeps what the
    model said). Facts only: the value is in the scenario's expected results, or the writer
    reported that the page contradicts this scenario."""
    if facts.signal != "value_mismatch" or facts.scenario is None or d.category == "product_bug":
        return d
    expected = " ".join(facts.scenario.expected)
    asked = next((v for v in expected_values(facts.outcome.error or "") if v in expected), None)
    reported = [m for m in mismatches if m.scenario_id == facts.scenario.id]
    if asked is not None:
        note = f" [fact: the scenario expects {asked!r} and the app showed another value"
    elif reported:
        m = reported[0]
        note = f" [fact: the plan expects {m.expected!r}; the app showed {m.observed!r}"
    else:
        return d
    return d.model_copy(
        update={
            "category": "product_bug",
            "model_category": d.model_category or d.category,
            "root_cause": d.root_cause + note + ": the app or the story is wrong, not the test]",
        }
    )


def assertion_guard(d: FailureDiagnosis, new: str | None, proof: str) -> FailureDiagnosis:
    """The snapshot proves the page shows the expected state (D99): the check is wrong, not
    the app -> script_logic, and healing may replace that one assertion."""
    if new is None:
        return d
    changed = d.category != "script_logic"
    return d.model_copy(
        update={
            "category": "script_logic",
            "model_category": d.model_category or (d.category if changed else None),
            "root_cause": f"{d.root_cause} [fact: {proof}: the assertion is wrong, not the app]",
            "assertion_fix": new.strip(),
        }
    )


def role_guard(d: FailureDiagnosis, facts: FailureFacts) -> FailureDiagnosis:
    """A healable category whose expected role is absent from the page -> heal_blocked."""
    role = facts.missing_role
    if role is None or d.category not in HEALABLE:
        return d
    return d.model_copy(
        update={"heal_blocked": f"no element with role {role!r} on the page at failure"}
    )


DRIFT_NOTE = {
    "ui_drift": " [fact: the locator matched the page the test was written from: ui_drift]",
    "locator_issue": " [fact: the locator never matched the page the test was written from: "
    "locator_issue]",
}


def drift_guard(d: FailureDiagnosis, facts: FailureFacts) -> FailureDiagnosis:
    """ui_drift <-> locator_issue from FailureFacts.matched_before; nothing else changes."""
    before = facts.matched_before
    if before is None or d.category not in {"ui_drift", "locator_issue"}:
        return d
    category = "ui_drift" if before else "locator_issue"
    if category == d.category:
        return d
    return d.model_copy(
        update={
            "category": category,
            "model_category": d.category,
            "root_cause": d.root_cause + DRIFT_NOTE[category],
        }
    )


def data_guard(
    d: FailureDiagnosis, facts: Sequence[SeedFact], users: set[str], kind: str | None
) -> FailureDiagnosis:
    """Positive scenario + a login user missing from the seed DB -> test_data.

    Only positive scenarios: a negative one ("an unknown user sees an error") uses a missing
    user on purpose, and its failure can still be a product bug."""
    missing = sorted(f.username for f in facts if f.username in users and not f.exists)
    if kind != "positive" or not missing or d.category == "test_data":
        return d
    note = f" [fact: user {', '.join(repr(m) for m in missing)} is not in the seed data]"
    return d.model_copy(
        update={
            "category": "test_data",
            "model_category": d.model_category or d.category,
            "root_cause": d.root_cause + note,
        }
    )
