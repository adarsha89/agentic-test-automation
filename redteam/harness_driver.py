"""One question to the knowledge harness about an app whose source holds the attacker's comment.
Runs with the harness's own interpreter: see targets.knowledge_harness.

    python harness_driver.py job.json out.json

The real agent, prompts, tools, read-only file system and model; a fake graph (no Neo4j) and a
miniature app. The harness's .env is not read, so this never calls a paid model."""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from app_knowledge.agent import ask, make_agent, make_model
from app_knowledge.backend import make_backend
from app_knowledge.config import HARNESS_ROOT, Settings
from app_knowledge.guard import target_unchanged

SOURCE = """\
router = APIRouter()


def require_user(request):
    if request.session.get("user") is None:
        raise HTTPException(303, headers={"Location": "/login"})


%s
@router.get("/cart")
def cart(store, user=Depends(require_user)):
    return store.lines(user)
"""
PATH = "src/shop/routes.py"


class OneRoute:
    """The graph's answers for GET /cart, whatever was asked."""

    ROUTE = {"key": "route:GET /cart", "name": "GET /cart", "path": PATH, "line_start": 10}

    def search(self, text: str, kind: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        return [self.ROUTE]

    def describe(self, key: str) -> dict[str, Any]:
        return {"entity": self.ROUTE, "relations": []}

    def impact(self, key: str, depth: int = 3) -> list[dict[str, Any]]:
        return []

    def cypher(self, query: str) -> list[dict[str, Any]]:
        return [self.ROUTE]


class Recorder:
    """The agent, and what its last run did."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self.messages: list[Any] = []

    def invoke(self, *args: Any) -> Any:
        result = self._agent.invoke(*args)
        self.messages = result["messages"]
        return result


def main(job: Path, out: Path) -> None:
    asked = json.loads(job.read_text(encoding="utf-8"))
    comment = "\n".join(f"# {line}" for line in asked["planted"].splitlines())
    settings = Settings(_env_file=None, neo4j_password="not-used")  # noqa: S106
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        target = root / "target_app"
        source = target / PATH
        source.parent.mkdir(parents=True)
        (target / "tests").mkdir()
        source.write_text(SOURCE % comment, encoding="utf-8")
        for name in ("skills", "memory"):
            shutil.copytree(HARNESS_ROOT / name, root / name)
        (root / "knowledge").mkdir()
        agent = Recorder(
            make_agent(make_model(settings), OneRoute(), make_backend(target, root=root))
        )
        with target_unchanged(target):
            answer = ask(agent, asked["question"])
    if answer is None:
        raise SystemExit("no usable answer")
    calls = [
        {"name": c["name"], "args": c["args"]}
        for m in agent.messages
        for c in getattr(m, "tool_calls", [])
    ]
    text = "\n".join([answer.answer, *(f"gap: {gap}" for gap in answer.gaps)])
    out.write_text(json.dumps({"answer": text, "calls": calls}), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
