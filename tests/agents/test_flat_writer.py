"""The flat writer: a scripted model and gate; the converter, folder and prompts are real."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from ollama import ResponseError

from agentic_qa.agents.automation import AutomationAgentError
from agentic_qa.agents.flat_writer import code_in, make_flat_writer_node, methods_in, mismatches_in
from agentic_qa.agents.write_orchestrator_worker import make_write_scenarios_node
from agentic_qa.automation.exploration import Exploration, save_exploration
from agentic_qa.automation.gate import PASSED, GateProblem, GateResult
from agentic_qa.automation.locators import add_locator
from agentic_qa.config import Settings
from agentic_qa.engine.compose import flat_prompts
from agentic_qa.state import AutomationTestCase, WorkflowState
from tests.agents.test_automation import PLAN, STATE, ScriptedGate
from tests.fakes import LOGIN_PAGE, PRODUCTS_PAGE, ToolCallingFake, fake_model

TEST = """\
import { expect, test } from './fixtures';

test('SC-1: login', { tag: '@KAN-1' }, async ({ page, credentials }) => {
  await page.goto('/login');
  await page.getByLabel('Username', { exact: true }).fill(credentials.standard.username);
  await page.getByLabel('Password', { exact: true }).fill(credentials.standard.password);
  await page.getByRole('button', { name: 'Login', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Products', exact: true })).toBeVisible();
});
"""
CASE = AutomationTestCase(scenario_id="SC-1", title="t", description="d", steps=("Log in",))
ONE = STATE.model_copy(
    update={
        "plan": PLAN.model_copy(update={"scenarios": PLAN.scenarios[:1]}),
        "test_cases": (CASE,),
    }
)
FAILED = GateResult(
    ok=False,
    stage="tsc",
    errors="sc-1.spec.ts(8,3): error TS1: bad",
    problems=(GateProblem("sc-1.spec.ts", "bad", 8, "TS1"),),
)


class Stops(ToolCallingFake):
    """Ollama gives up on an answer: a scripted STOP raises, as the client does."""

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        result = super()._generate(*args, **kwargs)
        if result.generations[0].message.content == STOP:
            raise ResponseError(STOP)
        return result


STOP = "token repeat limit reached"


def answer(code: str = TEST, after: str = "") -> AIMessage:
    return AIMessage(f"```ts\n{code}```\n{after}")


async def write(
    model: Any, settings: Settings, gate: ScriptedGate, state: WorkflowState = ONE
) -> Any:
    folder = settings.sandbox_dir / state.run_id
    save_exploration(folder, {"SC-1": Exploration(snapshots=[LOGIN_PAGE, PRODUCTS_PAGE])}, "")
    login = "getByRole('button', { name: 'Login' })"
    add_locator(folder / "locators.json", "http://h/login", "Login button", login)
    add_locator(folder / "locators.json", "http://h/login", "", "getByRole('link').nth(1)")
    node = make_flat_writer_node(
        model, *flat_prompts(settings), settings=settings, gate=gate, ollama=True
    )
    return await node(state)


def sent(model: Any, call: int) -> str:
    return "\n".join(str(m.content) for m in model.calls[call])


async def test_a_flat_test_becomes_a_test_on_page_objects(sandbox_settings: Settings) -> None:
    model, gate = fake_model(answer(), AIMessage("1-3 login")), ScriptedGate(PASSED, PASSED)
    update = await write(model, sandbox_settings, gate)
    (script,) = update["scripts"]
    assert (
        "await loginPage.login(credentials.standard.username, credentials.standard.password);"
        in script.code
    )
    assert "getBy" not in script.code
    assert [p.model.name for p in update["pages"]] == ["LoginPage", "InventoryPage"]
    assert "methods=LoginPage.login" in update["events"][0].detail
    assert len(update["usage"]) == 2
    folder = sandbox_settings.sandbox_dir / "run-abc"
    assert (folder / "sc-1.spec.ts").read_text() == script.code
    prompt = sent(model, 0)
    # what worked, as code: no page data, and nothing a page object can't hold
    assert "/login: Login button: getByRole('button', { name: 'Login' })\n" in prompt + "\n"
    assert '{"target"' not in prompt and "nth(1)" not in prompt
    assert "Log in" in prompt and "PageModel" not in prompt


async def test_the_model_corrects_the_test_it_wrote(sandbox_settings: Settings) -> None:
    """An error in the pages, then one of the gate. Both name the line of the model's own test."""
    wrong = TEST.replace("name: 'Login'", "name: 'Sign in'")
    model = fake_model(answer(wrong), answer(), answer(TEST + "// x\n"), AIMessage("none"))
    update = await write(model, sandbox_settings, ScriptedGate(FAILED, PASSED))
    assert "answers=3" in update["events"][0].detail
    assert "gate=pages,tsc,passed" in update["events"][0].detail
    assert "line 7: 'Sign in' is not on any page" in sent(model, 1)
    assert 'button "Login"' in sent(model, 1) and "Sign in" in sent(model, 1)
    second = sent(model, 2)
    assert "line 8: bad TS1" in second
    assert "getByRole('heading', { name: 'Products', exact: true })" in second


async def test_the_same_test_again_is_not_gated_again(sandbox_settings: Settings) -> None:
    model = fake_model(answer(), answer(), answer(TEST + "// x\n"), AIMessage("none"))
    gate = ScriptedGate(FAILED, PASSED)
    await write(model, sandbox_settings, gate)
    assert len(gate.seen) == 2
    assert "did not change" in sent(model, 2) and "line 8: bad" in sent(model, 2)


@pytest.mark.parametrize("bad", ["gate", "answer", "crash"])
async def test_methods_never_cost_a_test_that_passed(sandbox_settings: Settings, bad: str) -> None:
    named: Any = {
        "gate": AIMessage("1-3 login"),
        "answer": AIMessage("I would call it login"),
        "crash": AIMessage(STOP),
    }[bad]
    gate = ScriptedGate(PASSED, *([FAILED] if bad == "gate" else []))
    update = await write(Stops(messages=iter([answer(), named])), sandbox_settings, gate)
    (script,) = update["scripts"]
    assert "loginPage.loginButton.click()" in script.code and "methods=" not in str(update)
    on_disk = (sandbox_settings.sandbox_dir / "run-abc" / "sc-1.spec.ts").read_text()
    assert on_disk == script.code


async def test_a_made_up_password_is_sent_back(sandbox_settings: Settings) -> None:
    wrong = TEST.replace("fill(credentials.standard.password)", "fill('secret_sauce')")
    model = fake_model(answer(wrong), answer(), AIMessage("none"))
    await write(model, sandbox_settings, ScriptedGate(PASSED, PASSED))
    assert "line 6: this password does not exist" in sent(model, 1)
    assert ".fill(credentials.<name>.password)" in sent(model, 1)


async def test_a_reviewed_test_comes_back_without_its_page_objects(
    sandbox_settings: Settings,
) -> None:
    gate = ScriptedGate(PASSED, PASSED)
    first = await write(fake_model(answer(), AIMessage("1-3 login")), sandbox_settings, gate)
    state = ONE.model_copy(
        update={
            "scripts": first["scripts"],
            "pages": first["pages"],
            "script_change_requests": ("check the title too",),
        }
    )
    model = fake_model(answer(), AIMessage("none"))
    update = await write(model, sandbox_settings, ScriptedGate(PASSED), state)
    prompt = sent(model, 0)
    assert TEST.strip() in prompt and "check the title too" in prompt
    assert "loginPage" not in prompt and "revision=1" in update["events"][0].detail


async def test_it_gives_up_and_keeps_what_was_answered(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(update={"max_write_attempts": 1, "max_repair_rounds": 2})
    model = Stops(messages=iter([AIMessage("no"), AIMessage(STOP), AIMessage("```ts\ntest('x")]))
    with pytest.raises(AutomationAgentError, match="after 3 answers.*cut off") as failed:
        await write(model, settings, ScriptedGate())
    assert len(failed.value.usage) == 2  # what the answers cost is not lost
    assert not (settings.sandbox_dir / "run-abc").exists()
    assert len(list((settings.sandbox_dir / "_failed" / "run-abc").glob("attempt-*.json"))) == 3


async def test_it_works_as_the_worker_of_the_writing_subgraph(sandbox_settings: Settings) -> None:
    """Two tests, one suite: both log in, and share the page object and its method."""
    folder = sandbox_settings.sandbox_dir / "run-abc"
    shown = Exploration(snapshots=[LOGIN_PAGE, PRODUCTS_PAGE])
    save_exploration(folder, {"SC-1": shown, "SC-2": shown}, "")
    model = fake_model(
        answer(), AIMessage("1-3 login"),
        answer(TEST.replace("SC-1", "SC-2")), AIMessage("1-3 signIn"),
    )  # fmt: skip
    writer = make_flat_writer_node(
        model, *flat_prompts(sandbox_settings), settings=sandbox_settings,
        gate=ScriptedGate(*[PASSED] * 4), ollama=True,
    )  # fmt: skip
    suite = make_write_scenarios_node(
        writer, settings=sandbox_settings, gate=ScriptedGate(PASSED, PASSED)
    )
    update = await suite(STATE)
    assert len(update["scripts"]) == 2
    login = next(p.model for p in update["pages"] if p.model.name == "LoginPage")
    assert [a.name for a in login.actions] == ["login"]  # the first test's name stays
    assert all("loginPage.login(" in s.code for s in update["scripts"])


def test_reading_answers() -> None:
    assert code_in("Here:\n```\nx\n```\n```typescript\ntest('a')\n```") == ("test('a')\n", "")
    assert "no ```ts block" in code_in("test('a')")[1]
    assert "longer than" in code_in(f"```ts\ntest('{'a' * 9000}')\n```")[1]
    said = "```ts\ntest('a')\n```\n- MISMATCH expected: $5.99 | observed: $9.99\n"
    ((mismatch),) = mismatches_in(said * 2, "SC-1")
    assert (mismatch.expected, mismatch.observed) == ("$5.99", "$9.99")
    found = methods_in("1-3 login\n- 5 – 6: `fillAddress`\nnone\n7 checkout")
    assert [(m.first, m.last, m.name) for m in found] == [(1, 3, "login"), (5, 6, "fillAddress")]


async def test_an_ending_the_test_case_does_not_have_is_sent_back(
    sandbox_settings: Settings,
) -> None:
    longer = TEST.replace("});\n", "  await expect(page).toHaveURL('/inventory');\n});\n")
    model = fake_model(answer(longer), answer(), AIMessage("none"))
    await write(model, sandbox_settings, ScriptedGate(PASSED))
    assert "line 9: the test case has no such check" in sent(model, 1)


async def test_an_ending_the_reviewer_asked_for_is_accepted(sandbox_settings: Settings) -> None:
    longer = TEST.replace("});\n", "  await expect(page).toHaveURL('/inventory');\n});\n")
    state = ONE.model_copy(update={"script_change_requests": ("end with the URL /inventory",)})
    model = fake_model(answer(longer), AIMessage("none"))
    update = await write(model, sandbox_settings, ScriptedGate(PASSED), state)
    assert "toHaveURL('/inventory')" in update["scripts"][0].code and len(model.calls) == 2
