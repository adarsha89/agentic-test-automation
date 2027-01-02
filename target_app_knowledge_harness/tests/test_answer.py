from pathlib import Path

import pytest

from app_knowledge.answer import Citation, KnowledgeAnswer, locate, problems

ROUTES = "/target_app/src/shop/routes.py"
QUOTE = "router = APIRouter()"


def test_code_supplies_the_line(root: Path) -> None:
    assert locate(Citation(path=ROUTES, quote=QUOTE), root / "target_app") == 4


@pytest.mark.parametrize(
    ("path", "quote", "problem"),
    [
        (ROUTES, "router = FastAPI()", "not in the file"),
        ("/target_app/src/shop/nope.py", QUOTE, "no such file"),
        ("/target_app/.env", "SECRET=do-not-read", "not a target_app source"),
        ("/target_app/src/../.env", "SECRET=do-not-read", "not a target_app source"),
        ("/knowledge/cart.md", QUOTE, "not a target_app source"),
    ],
)
def test_a_bad_citation_is_named(root: Path, path: str, quote: str, problem: str) -> None:
    assert problem in str(locate(Citation(path=path, quote=quote), root / "target_app"))


def test_no_citation_needs_a_stated_gap(root: Path) -> None:
    assert problems(KnowledgeAnswer(answer="Yes.", citations=[]), root / "target_app")
    assert not problems(KnowledgeAnswer(answer="?", citations=[], gaps=["no email code"]), root)
