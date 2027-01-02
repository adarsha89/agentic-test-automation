"""target_app on disk -> Facts. Reads files; writes nothing."""

import hashlib
from pathlib import Path

from app_knowledge.extract_python import extract_python
from app_knowledge.extract_templates import extract_templates
from app_knowledge.facts import Facts, Node

PATTERNS = ("src/**/*.py", "src/**/*.html", "tests/**/*.py")


def read_sources(target: Path) -> dict[str, str]:
    files = sorted({f for pattern in PATTERNS for f in target.glob(pattern)})
    return {f.relative_to(target).as_posix(): f.read_text("utf-8") for f in files}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_facts(sources: dict[str, str]) -> Facts:
    facts = Facts(file_hashes={path: sha(text) for path, text in sources.items()})
    for path, text in sources.items():
        facts.add(Node(f"file:{path}", "File", path, path, 1, text.count("\n"), path))
    extract_python({p: t for p, t in sources.items() if p.endswith(".py")}, facts)
    extract_templates({p: t for p, t in sources.items() if p.endswith(".html")}, facts)
    # An edge to something never defined (a test asserting an id with a real SKU, say) is dropped.
    facts.edges = {e for e in facts.edges if e.source in facts.nodes and e.target in facts.nodes}
    return facts
