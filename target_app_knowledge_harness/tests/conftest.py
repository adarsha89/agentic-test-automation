"""A miniature target app and scripted doubles. No network, no model, no Neo4j."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

ROUTES = """\
from typing import Annotated
from fastapi import APIRouter, Depends

router = APIRouter()

def require_user():
    raise HTTPException(303, headers={"Location": "/login"})

UserDep = Annotated[str, Depends(require_user)]

@router.get("/login")
def login_page(request):
    return _render(request, "login.html")

@router.get("/cart")
def cart(store, user: UserDep):  # REQ-CART-001..002
    return store.lines(user)

@router.post("/cart/{sku}/add")
def add(store, user: UserDep, sku):
    return _see_other("/cart")
"""
STORE = '''\
_SCHEMA = """
CREATE TABLE IF NOT EXISTS cart_items (sku TEXT);
"""

class Store:
    def lines(self, user):
        return self.conn.execute("SELECT sku FROM cart_items WHERE user = ?", (user,))

    def clear(self, user):
        self.conn.execute("DELETE FROM cart_items WHERE user = ?", (user,))
'''
LOGIN = """\
{# v2 renames the badge #}
{% set badge = "basket" if variant == "v2" else "cart-badge" %}
<span data-testid="{{ badge }}">1</span>
<form method="post" action="/cart/{{ line.sku }}/add">
  <label for="qty">Quantity</label><input id="qty" name="qty">
  <input type="hidden" name="return_to">
  <button>{{ "Put" if variant == "v2" else "Add" }} {{ line.name }}</button>
</form>
<a href="/cart" data-testid="cart-link">Cart</a>
"""
TESTS = """\
def test_add(client):
    assert client.post("/cart/sf-mug/add").status_code == 303
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    files = {
        "target_app/src/shop/routes.py": ROUTES,
        "target_app/src/shop/store.py": STORE,
        "target_app/src/shop/templates/login.html": LOGIN,
        "target_app/tests/test_cart.py": TESTS,
        "target_app/.env": "SECRET=do-not-read\n",
        "memory/app.md": "# facts\n",
        "skills/trace/SKILL.md": "---\nname: trace\ndescription: Trace a behaviour.\n---\nsteps\n",
        "knowledge/.gitkeep": "",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


class ScriptedModel(GenericFakeChatModel):
    """Plays fixed replies and records the tools it was offered."""

    offered: list[set[str]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":  # type: ignore[override]
        self.offered.append({t["name"] if isinstance(t, dict) else t.name for t in tools})
        return self


def scripted(*replies: AIMessage) -> ScriptedModel:
    messages: Iterator[AIMessage] = iter(replies)
    return ScriptedModel(messages=messages, offered=[])


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


class FakeGraph:
    def search(self, text: str, kind: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        return [{"key": "route:GET /cart", "path": "src/shop/routes.py", "line_start": 15}]

    def describe(self, key: str) -> None:
        return None

    def impact(self, key: str, depth: int = 3) -> list[dict[str, Any]]:
        return []
