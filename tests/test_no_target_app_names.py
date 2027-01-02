"""The code of the QA app knows no application under test: what belongs to ShopFlow is in
target_app/ (its users, start and settings: target_app/target.json).

Checked: every source file below, comments left out (they may tell the history), and everything
a model is sent: the current prompts and the JSON schemas of the answers.
"""

import importlib
import inspect
import io
import json
import re
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel

from agentic_qa.config import PROJECT_ROOT
from agentic_qa.prompts.registry import DEFAULT_VERSIONS, get_prompt

SEED = PROJECT_ROOT / "target_app" / "src" / "shopflow_target" / "seed.py"
TARGET = PROJECT_ROOT / "target_app" / "target.json"
FOLDERS = ("src", "e2e", "web/src")
SUFFIXES = {".py", ".ts", ".tsx", ".js", ".mjs"}

# What still starts, resets or reads ShopFlow itself. It leaves with general "start the app" and
# "reset the data" settings and a move to target_app/. Add nothing here: put it in target_app/.
STILL_THERE = {
    "src/agentic_qa/execution/throwaway.py": "starts it",
    "src/agentic_qa/tools/shopflow_db_server.py": "reads its database",
    "src/agentic_qa/tools/mcp_servers.py": "starts the database server",
    "src/ai-knowledge-rag-app/ingest.py": "the collection its documents are in",
    "e2e/fixtures.ts": "empties its cart, and the password of tests written before 2026-12-29",
    "e2e/smoke.spec.ts": "its own smoke test",
}
# Words of a shop: fine in code that reads any page, not in what a model is told about its own app
SHOP_WORDS = re.compile(
    r"\b(shop|cart|carts|basket|checkout|product(?! bug)|products|inventory|mug|buy)\b"
    r"|(?:cart|basket|checkout|product)(?=[A-Z])|(?<=[a-z])(?:Cart|Basket|Checkout|Product)",
)


def _names() -> re.Pattern[str]:
    """ShopFlow's name, users and products, from its own seed data."""
    seed = SEED.read_text(encoding="utf-8")
    users = re.findall(r'SeedUser\(f?"(\w+?)(?:_\{.*?\})?"', seed)
    products = re.findall(r'SeedProduct\("([\w-]+)", "([^"]+)"', seed)
    assert len(users) >= 3 and len(products) >= 6, "seed.py changed: read it another way"
    words = {*users, *(w for p in products for w in p)}
    fixed = ["shopflow", "demo_?password"]
    return re.compile("|".join([*fixed, *map(re.escape, sorted(words))]), re.IGNORECASE)


NAMES = _names()


def _without_comments(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".py":
        return re.sub(r"/\*.*?\*/|(?<![:'\"])//[^\n]*", "", text, flags=re.DOTALL)
    lines = text.splitlines(keepends=True)
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            row, column = token.start
            lines[row - 1] = lines[row - 1][:column] + "\n"
    return "".join(lines)


def _sources() -> list[Path]:
    return sorted(
        p
        for folder in FOLDERS
        for p in (PROJECT_ROOT / folder).rglob("*")
        if p.suffix in SUFFIXES and "node_modules" not in p.parts and ".test." not in p.name
    )


def _found(text: str) -> list[str]:
    return [
        f"{number}: {line.strip()[:100]}"
        for number, line in enumerate(text.splitlines(), 1)
        if NAMES.search(line)
    ]


def test_no_source_file_names_the_target_app() -> None:
    files = _sources()
    assert len(files) > 100
    leaks = {
        name: found
        for path in files
        if (name := path.relative_to(PROJECT_ROOT).as_posix()) not in STILL_THERE
        and (found := _found(_without_comments(path)))
    }
    assert not leaks, f"move this to target_app/: {json.dumps(leaks, indent=2)}"


def test_no_file_name_names_the_target_app() -> None:
    named = {p.relative_to(PROJECT_ROOT).as_posix() for p in _sources() if NAMES.search(p.name)}
    assert named <= STILL_THERE.keys()


@pytest.mark.parametrize("name", STILL_THERE)
def test_every_exception_is_still_needed(name: str) -> None:
    assert _found(_without_comments(PROJECT_ROOT / name)), f"take {name} out of STILL_THERE"


@pytest.mark.parametrize("name", DEFAULT_VERSIONS)
def test_no_current_prompt_talks_about_a_shop(name: str) -> None:
    template = get_prompt(name).template
    assert not NAMES.findall(template) and not SHOP_WORDS.findall(template)


def _models() -> Iterator[type[BaseModel]]:
    for module in ("agentic_qa.state", "agentic_qa.agents.explore_and_enhance_scenarios"):
        importlib.import_module(module)
        for _, item in inspect.getmembers(sys.modules[module], inspect.isclass):
            if issubclass(item, BaseModel) and item.__module__ == module:
                yield item


def test_no_answer_schema_talks_about_a_shop() -> None:
    models = list(_models())
    assert len(models) > 20
    leaks = {}
    for model in models:
        text = json.dumps(model.model_json_schema())
        if found := [*NAMES.findall(text), *SHOP_WORDS.findall(text)]:
            leaks[model.__name__] = found
    assert not leaks


@pytest.mark.parametrize(
    "leak", ["ShopFlow", "standard_user", "automation_user_03", "Coffee Mug", "demoPassword"]
)
def test_the_check_finds_a_leak(leak: str) -> None:
    assert _found(f"x = {leak!r}")


def test_the_settings_of_the_target_app_are_engine_settings() -> None:
    from agentic_qa.engine.config import EngineConfig

    values = json.loads(TARGET.read_text(encoding="utf-8"))
    assert values.keys() <= EngineConfig.model_fields.keys()
    config = EngineConfig(llm_provider="ollama", chat_model="m", **values)
    assert config.target_throwaway and config.usernames["standard"] == "standard_user"
