"""D103: every approval gate says what it is for, what "y" does and what a rejection does."""

from typing import Any

import pytest
from pydantic import HttpUrl

from agentic_qa import graph
from agentic_qa.approvals import describe_approval
from agentic_qa.config import Settings

BRANCH = "agentic-qa/shop-20-0123abcd"


def _commit(target: str) -> dict[str, Any]:
    return {
        "kind": "approve_commit",
        "commit": {"target": target, "branch": BRANCH, "message": "MODEL TEXT", "files": [{}, {}]},
    }


PAYLOADS: dict[str, dict[str, Any]] = {
    "change_plan": {"kind": "approve_change_plan", "items": [{}, {}], "conventions": "MODEL TEXT"},
    "scripts": {"kind": "approve_scripts", "scripts": ["a", "b"], "pages": ["p"]},
    "repo_tests": {
        "kind": "approve_scripts",
        "scripts": [],
        "pages": [],
        "repo": "https://example.com/r.git @ 0123 (project chromium)",
        "repo_tests": ["a.spec.ts > one"],
        "repo_files": 9,
    },
    "heal": {"kind": "approve_heal", "patches": [{}], "assertion_patches": [{}, {}]},
    "repo_changes": {
        "kind": "approve_repo_changes",
        "branch": BRANCH,
        "files": [{}],
        "notes": "MODEL TEXT",
        "diff": "",
    },
    "defects": {"kind": "approve_defects", "defects": [{"summary": "MODEL TEXT"}, {}]},
    "failing": {
        "kind": "approve_failing_tests",
        "failing_tests": [{"test_id": "SC-2", "bug": "KAN-41", "root_cause": "MODEL TEXT"}],
    },
    "commit_test_repo": _commit("test_repo"),
    "commit_automation_repo": _commit("automation_repo"),
}


@pytest.mark.parametrize("with_settings", [True, False])
@pytest.mark.parametrize(
    ("name", "approve", "reject"),
    [
        ("change_plan", "writes the tests from this plan (2 items)", "the run ends"),
        ("scripts", "run 2 test scripts with 1 page object against", "no test is run"),
        ("repo_tests", "run 1 test from https://example.com/r.git @ 0123", "no test is run"),
        ("heal", "apply 1 locator fix and 2 assertion fixes", "no fix is applied"),
        ("repo_changes", f"write 1 file to branch {BRANCH} in", "nothing is written"),
        ("defects", "create up to 2 bugs in Jira", "no bug is filed"),
        ("commit_test_repo", f"commit 2 files to branch {BRANCH} in", "no commit is made"),
        ("commit_automation_repo", f"commit 2 files to branch {BRANCH} in", "no commit is made"),
    ],
)
def test_each_gate_says_what_yes_and_no_do(
    sandbox_settings: Settings, name: str, approve: str, reject: str, with_settings: bool
) -> None:
    payload = PAYLOADS[name]
    text = describe_approval(payload, sandbox_settings if with_settings else None)
    assert approve in text.approve
    assert reject in text.reject
    assert f"Approval needed: {text.step} ({payload['kind']})" in text.block()
    assert text.prompt() == f"Approve: {text.step}? [y/N] "
    assert "MODEL TEXT" not in text.block()  # a model never words its own approval


def test_writes_name_their_target(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(
        update={"jira_project": "SHOP", "jira_url": HttpUrl("https://example.atlassian.net")}
    )

    def approve(name: str) -> str:
        return describe_approval(PAYLOADS[name], settings).approve

    assert "Jira project SHOP at https://example.atlassian.net (" in approve("defects")
    assert str(settings.automation_repo_dir) in approve("repo_changes")
    assert str(settings.automation_repo_dir) in approve("commit_automation_repo")
    assert str(settings.test_repo_dir) in approve("commit_test_repo")


def test_only_the_fixes_that_exist_are_named() -> None:
    payload = {"kind": "approve_heal", "patches": [{}, {}], "assertion_patches": []}
    text = describe_approval(payload)
    assert "apply 2 locator fixes to" in text.approve
    assert "assertion" not in text.approve


def test_every_gate_in_the_graph_has_a_description() -> None:
    gates = {name for name in vars(graph) if name.startswith("approve_")}
    assert gates == {p["kind"] for p in PAYLOADS.values()}


def test_an_unknown_gate_is_refused() -> None:
    with pytest.raises(ValueError, match="approve_everything"):
        describe_approval({"kind": "approve_everything"})
