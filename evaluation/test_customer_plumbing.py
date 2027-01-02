"""The customer driver without a model (no `eval` marker): real engine, stub agents."""

import dataclasses
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentic_qa.engine.compose import RunRequest
from agentic_qa.engine.config import SANDBOX_ROOT
from agentic_qa.integrations.sources import make_source
from evaluation import customer
from evaluation.customer import NO, REPAIR, YES, customer_config, drive, person

RUN = "a" * 32


@pytest.fixture
def root() -> Iterator[Path]:
    folder = SANDBOX_ROOT / "work" / "eval-plumbing"
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _request() -> RunRequest:
    source = make_source("text", "inline", "As a user I can log in")
    return RunRequest(run_id=RUN, story_id="S1", sources=(source,), stub=True)


def test_an_approved_run_shows_its_screens_and_ends_done(root: Path) -> None:
    run = drive(customer_config(root, RUN), _request(), person())
    assert [s["kind"] for s in run.screens] == ["approve_scripts"]
    assert "run_id" not in run.screens[0]  # what the web app gets, not the raw interrupt
    assert run.status == "done"
    assert run.steps.index("approve_scripts") < run.steps.index("execution")


def test_a_rejected_run_executes_nothing(root: Path) -> None:
    run = drive(customer_config(root, RUN), _request(), person(tests=NO))
    assert run.status == "rejected"
    assert "execution" not in run.steps


def test_the_person_asks_for_a_repair_only_when_one_is_offered() -> None:
    answers = person(answer="50")
    assert answers({"kind": "review_failures", "healable": ["SC-1"]}) == REPAIR
    assert answers({"kind": "review_failures", "healable": []}) == NO
    assert answers({"kind": "approve_heal"}) == YES
    assert answers({"kind": "approve_defects"}) == NO  # an eval never files or pushes
    assert answers({"kind": "clarify_requirement"})["answer"] == "50"


def test_the_workspace_decides_the_agents_settings(root: Path) -> None:
    config = customer_config(root, RUN, variant="v2")
    assert config.target_app_name == "ShopFlow" and config.target_ui_variant == "v2"
    assert config.chat_model == customer.MODEL and config.max_heal_rounds == 3
    assert config.sandbox_dir.is_relative_to(root.resolve())


def test_a_hosted_model_needs_its_name_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(customer, "PROVIDER", "anthropic")
    monkeypatch.setattr(customer, "MODEL", "")
    with pytest.raises(ValueError, match="EVAL_AGENT_MODEL"):
        customer.server_settings()


def test_every_plan_case_says_what_it_expects() -> None:
    assert len({c.id for c in customer.PLAN_CASES}) == len(customer.PLAN_CASES)
    for case in customer.PLAN_CASES:
        assert case.must_plan, case.id
        assert dataclasses.replace(case, answer="").asked_for in case.asked_for
