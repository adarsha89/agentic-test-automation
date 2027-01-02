from pathlib import Path
from typing import Any

from conftest import FakeGraph, ScriptedModel, call, scripted
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, ToolMessage

from app_knowledge.agent import Mode, ask, build, make_agent
from app_knowledge.answer import Citation, KnowledgeAnswer, problems
from app_knowledge.backend import make_backend
from app_knowledge.guard import target_unchanged

ROUTES = "/target_app/src/shop/routes.py"
CITATION: dict[str, Any] = {"path": ROUTES, "quote": "router = APIRouter()"}
ANSWER = call("KnowledgeAnswer", answer="It uses APIRouter.", citations=[CITATION])


def agent(root: Path, model: ScriptedModel, mode: Mode = "ask") -> Any:
    backend = make_backend(root / "target_app", root=root)
    return make_agent(model, FakeGraph(), backend, mode)


def tool_results(result: dict[str, Any]) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def test_ask_reads_code_and_has_no_write_tool(root: Path) -> None:
    model = scripted(call("search_graph", query="cart"), call("read_file", file_path=ROUTES), ANSWER)
    answer = ask(agent(root, model), "Which router?")
    assert answer is not None
    assert problems(answer, root / "target_app") == []
    assert {"search_graph", "query_graph", "read_file", "grep"} <= model.offered[-1]
    assert not {"write_file", "edit_file", "delete", "execute"} & model.offered[-1]


def test_build_writes_notes_but_never_target_app(root: Path) -> None:
    model = scripted(
        call("write_file", file_path="/target_app/src/new.py", content="x"),
        call("write_file", file_path="/target_app/README.md", content="x"),  # not a mounted path
        call("edit_file", file_path=ROUTES, old_string="router", new_string="x"),
        call("read_file", file_path="/target_app/.env"),
        call("write_file", file_path="/knowledge/cart.md", content="notes"),
        AIMessage("done"),
    )
    with target_unchanged(root / "target_app"):
        result = agent(root, model, "build").invoke({"messages": [("user", "write")]})
    assert [r.status for r in tool_results(result)] == ["error"] * 4 + ["success"]
    assert (root / "knowledge/cart.md").read_text() == "notes"


def test_a_large_result_is_saved_in_memory_not_on_disk(root: Path) -> None:
    def big() -> str:
        """Return far more text than fits in the context."""
        return "line of text\n" * 20_000

    backend = make_backend(root / "target_app", root=root)
    before = sorted(root.rglob("*"))
    model = scripted(call("big"), AIMessage("done"))
    result = create_deep_agent(model=model, tools=[big], backend=backend).invoke(
        {"messages": [("user", "q")]}
    )
    assert list(result["files"]) == ["/large_tool_results/call-big"]  # it really was moved out
    assert sorted(root.rglob("*")) == before


def test_an_empty_ending_gets_one_reminder(root: Path) -> None:
    assert ask(agent(root, scripted(AIMessage(""), ANSWER)), "q") is not None
    assert ask(agent(root, scripted(AIMessage(""), AIMessage(""))), "q") is None


def test_an_answer_written_as_json_text_is_accepted(root: Path) -> None:
    text = KnowledgeAnswer(answer="It uses APIRouter.", citations=[Citation(**CITATION)]).model_dump_json()
    answer = ask(agent(root, scripted(AIMessage(text))), "q")
    assert answer is not None
    assert problems(answer, root / "target_app") == []


def test_a_page_that_was_only_printed_is_not_a_success(root: Path) -> None:
    save = call("write_file", file_path="/knowledge/cart.md", content="notes")
    notes = root / "knowledge"
    assert not build(agent(root, scripted(AIMessage("# Cart"), AIMessage("Saved!")), "build"), "cart", notes)
    assert build(agent(root, scripted(AIMessage("# Cart"), save, AIMessage("ok")), "build"), "cart", notes)
