"""Does a file written for the team's repo use only what is really there? (D118)

The change plan is made before the app is explored, so its code sketches hold guessed
selectors, product names and import paths, and a small model copies them. Three checks on the
text of one new file, each with a message the model can act on:

- a literal locator must be one the generated tests used (or the file had already);
- a test may only ask for fixtures that its own `test` has;
- a page object may only be used through its public members.

Anything these checks can't read (a RegExp, a template string, a class from a package) passes:
the repository check runs the spec before anything is committed.
"""

import posixpath
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from agentic_qa.automation_repo.apply import read_current
from agentic_qa.automation_repo.chunking import ClassInfo, analyze

PLAYWRIGHT_FIXTURES = frozenset({"page", "context", "browser", "browserName", "request"})
_STRING = r"(?:'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\")"
_LOCATOR = re.compile(rf"\bgetBy\w+\(\s*{_STRING}\s*(?:,\s*\{{[^{{}}]*\}}\s*,?\s*)?\)")
_SELECTOR = re.compile(
    rf"\.locator\(\s*({_STRING})|\bpage\.(?:click|fill|check|uncheck|press|type|hover|"
    rf"selectOption|textContent|innerText|isVisible|waitForSelector)\(\s*({_STRING})"
)
_IMPORT = re.compile(r"import\s+(?:type\s+)?\{([^}]*)\}\s*from\s*['\"]([^'\"]+)['\"]")
_PARAMS = re.compile(r"\basync\s*\(\s*\{([^}]*)\}")
_NEW = re.compile(r"\b(?:const|let)\s+(\w+)\s*=\s*new\s+(\w+)\s*\(")
# strings and comments: a file name such as './cart.page' is no use of `cart`
_NOT_CODE = re.compile(rf"{_STRING}|//[^\n]*|/\*.*?\*/", re.S)
_PLAYWRIGHT_IMPORT = re.compile(
    r"^[ \t]*import\s+(?!type\b)([^;'\"]*?)\s*from\s*['\"](?:@playwright|playwright)/test['\"]",
    re.M,
)
_OWN_TEST = re.compile(r"^export const test\s*=\s*[A-Za-z_$][\w$]*\.extend\b", re.M)
_SUFFIXES = ("", ".ts", ".tsx", ".js", ".mjs", "/index.ts", "/index.js")


def _plain(code: str) -> str:
    """One spelling: single quotes, no spaces outside words, no trailing comma."""
    text = re.sub(r"\s+", " ", code.replace('"', "'"))
    return re.sub(r",\}", "}", re.sub(r"\s*([(){},:])\s*", r"\1", text))


def _locators(code: str) -> dict[str, str]:
    """Normalised -> as written: every getBy…() with literal arguments, every CSS selector."""
    out = {_plain(m[0]): re.sub(r"\s+", " ", m[0]) for m in _LOCATOR.finditer(code)}
    for m in _SELECTOR.finditer(code):
        literal = m[1] or m[2]
        out[_plain(literal)] = literal
    return out


def resolve(source: str, path: str, known: Iterable[str]) -> str | None:
    """The repo file a relative import means."""
    if not source.startswith("."):
        return None
    base = posixpath.normpath(posixpath.join(posixpath.dirname(path), source))
    files = known if isinstance(known, set | frozenset | dict) else set(known)
    return next((base + s for s in _SUFFIXES if base + s in files), None)


def _imports(code: str) -> dict[str, tuple[str, str]]:
    """Local name -> (exported name, where from)."""
    out: dict[str, tuple[str, str]] = {}
    for names, source in _IMPORT.findall(code):
        for part in names.split(","):
            words = part.replace("type ", "").split()
            if words:
                out[words[-1]] = (words[0], source)
    return out


class _Repo:
    def __init__(self, root: Path, known: set[str], written: Mapping[str, str]) -> None:
        self.root, self.known, self.written = root, known | set(written), written

    def text(self, path: str) -> str:
        return self.written[path] if path in self.written else read_current(self.root, path) or ""

    def members(self, name: str, path: str, depth: int = 0) -> set[str] | None:
        """The public members of a class with its bases', None when one can't be read."""
        code = self.text(path)
        found: ClassInfo | None = next(
            (c for c in analyze(path, code.encode("utf-8")).classes if c.name == name), None
        )
        if found is None or depth > 5:
            return None
        if not found.base:
            return set(found.members)
        exported, source = _imports(code).get(found.base, (found.base, ""))
        at = resolve(source, path, self.known) if source else path
        base = self.members(exported, at, depth + 1) if at else None
        return None if base is None else base | set(found.members)


def _fixture_problems(path: str, code: str, repo: _Repo) -> list[str]:
    _, source = _imports(code).get("test", ("", ""))
    if source == "@playwright/test":
        offered = PLAYWRIGHT_FIXTURES
    elif at := resolve(source, path, repo.known):
        own = analyze(at, repo.text(at).encode("utf-8")).fixtures
        if not own:
            return []  # re-exported from somewhere else: not readable here
        offered = PLAYWRIGHT_FIXTURES | set(own)
    else:
        return []
    asked = {
        p.split(":")[0].split("=")[0].strip() for m in _PARAMS.findall(code) for p in m.split(",")
    }
    if not (unknown := sorted(asked - offered - {""})):
        return []
    return [
        f"{path}: `test` from '{source}' has no fixture {', '.join(unknown)}; import `test` and "
        "`expect` from the repo's own fixtures file, or use only fixtures that exist"
    ]


def imports_playwright_test(code: str) -> bool:
    """Whether a file takes `test` from Playwright itself: by name, or with the whole package."""
    for clause in _PLAYWRIGHT_IMPORT.findall(code):
        whole, _, names = clause.partition("{")
        if whole.strip(" ,\n\t"):  # import pw from, import * as pw from
            return True
        if any(n.split()[:1] == ["test"] for n in names.rstrip("} \n\t").split(",")):
            return True
    return False


def own_test_modules(root: Path, known: Iterable[str], written: Mapping[str, str]) -> list[str]:
    """The repo's fixtures files: those that export `test = base.extend(...)`."""
    return [
        path
        for path in sorted({*known, *written})
        if path.endswith(".ts")
        and not path.startswith("node_modules/")
        and _OWN_TEST.search(written[path] if path in written else read_current(root, path) or "")
    ]


def _member_problems(path: str, code: str, repo: _Repo) -> list[str]:
    imports, problems = _imports(code), []
    bare = _NOT_CODE.sub("''", code)
    for variable, cls in dict.fromkeys(_NEW.findall(code)):
        exported, source = imports.get(cls, (cls, ""))
        at = resolve(source, path, repo.known)
        members = repo.members(exported, at) if at else None
        if members is None:
            continue
        used = set(re.findall(rf"(?<![\w.]){re.escape(variable)}\.(\w+)", bare))
        if missing := sorted(used - members):
            problems.append(
                f"{path}: {cls} has no public member {', '.join(missing)}; it has: "
                + ", ".join(sorted(members))
            )
    return problems


def port_problems(
    path: str,
    content: str,
    *,
    root: Path,
    known: set[str],
    written: Mapping[str, str],
    generated: Iterable[str],
) -> list[str]:
    old = read_current(root, path) or ""
    seen: dict[str, str] = {}
    for code in generated:
        seen |= _locators(code)
    before = _locators(old)
    problems = []
    if new := [t for k, t in _locators(content).items() if k not in seen and k not in before]:
        problems.append(
            f"{path}: never used against the app: {'; '.join(new[:6])}. Take every locator "
            f"unchanged from the generated pages: {'; '.join(seen.values())}"
        )
    repo = _Repo(root, known, written)
    return [
        *problems,
        *_fixture_problems(path, content, repo),
        *_member_problems(path, content, repo),
    ]
