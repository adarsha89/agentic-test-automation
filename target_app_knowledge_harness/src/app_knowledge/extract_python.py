"""Python source -> facts, with `ast` only. target_app is never imported or executed."""

import ast
import re
from collections import defaultdict
from collections.abc import Iterator

from app_knowledge.facts import Facts, Node

HTTP = {"get", "post", "put", "patch", "delete"}
REQ = re.compile(r"REQ-([A-Z]+)-(\d{3})(?:\.\.(\d{3}))?")
# (?!IF\b): prose such as "CREATE TABLE IF NOT EXISTS + seed" in a docstring isn't a table named IF.
CREATE = re.compile(r"CREATE TABLE(?: IF NOT EXISTS)? (?!IF\b)(\w+)", re.I)
WRITES = re.compile(r"(?:INSERT INTO|DELETE FROM|UPDATE)\s+(\w+)", re.I)
READS = re.compile(r"(?<!DELETE )(?:FROM|JOIN)\s+(\w+)", re.I)
TEST_ID = re.compile(r'data-testid="([^"]+)"')
Func = ast.FunctionDef | ast.AsyncFunctionDef


def requirement_ids(text: str) -> set[str]:
    """REQ-AUTH-001..003 means 001, 002 and 003."""
    found: set[str] = set()
    for area, first, last in REQ.findall(text):
        found |= {f"REQ-{area}-{n:03d}" for n in range(int(first), int(last or first) + 1)}
    return found


def strings(node: ast.AST) -> Iterator[str]:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            yield child.value


def functions(tree: ast.Module) -> Iterator[tuple[str, Func]]:
    for item in tree.body:
        if isinstance(item, Func):
            yield item.name, item
        elif isinstance(item, ast.ClassDef):
            for member in item.body:
                if isinstance(member, Func):
                    yield f"{item.name}.{member.name}", member


def first_line(func: Func) -> int:
    return min([func.lineno, *(d.lineno for d in func.decorator_list)])


def extract_python(sources: dict[str, str], facts: Facts) -> None:
    trees = {path: ast.parse(text) for path, text in sources.items()}
    by_name: dict[str, list[str]] = defaultdict(list)
    _definitions(sources, trees, facts, by_name)
    # Second pass: a call or a URL can point at something defined in a later file.
    routes = [n.name.split(" ", 1) for n in facts.nodes.values() if n.kind == "Route"]
    for path, tree in trees.items():
        aliases = _dependency_aliases(tree)
        for name, func in functions(tree):
            _relations(f"function:{path}::{name}", path, func, facts, by_name, routes, aliases)


def _definitions(
    sources: dict[str, str],
    trees: dict[str, ast.Module],
    facts: Facts,
    by_name: dict[str, list[str]],
) -> None:
    for path, tree in trees.items():
        source, lines = sources[path], sources[path].splitlines()
        file_key = f"file:{path}"
        for req in requirement_ids(source):
            facts.add(Node(f"requirement:{req}", "Requirement", req, text=req))
            facts.link(file_key, "MENTIONS", f"requirement:{req}")
        for item in tree.body:
            if isinstance(item, ast.ClassDef):
                end = item.end_lineno or item.lineno
                body = "\n".join(lines[item.lineno - 1 : end])
                key = facts.add(
                    Node(
                        f"class:{path}::{item.name}",
                        "Class",
                        item.name,
                        path,
                        item.lineno,
                        end,
                        body,
                    )
                )
                facts.link(file_key, "DEFINES", key)
            elif isinstance(item, ast.Assign) and getattr(item.targets[0], "id", "") == "KNOWN_BUGS":
                for bug in strings(item.value):
                    line = next(i for i, text in enumerate(lines, 1) if f'"{bug}"' in text)
                    facts.add(Node(f"bug:{bug}", "SeededBug", bug, path, line, line, lines[line - 1]))
        for text in strings(tree):
            for table in CREATE.findall(text):
                line = next(i for i, t in enumerate(lines, 1) if re.search(rf"CREATE TABLE.*\b{table}\b", t))
                facts.add(Node(f"table:{table}", "Table", table, path, line, line, f"table {table}"))
        for name, func in functions(tree):
            start, end = first_line(func), func.end_lineno or func.lineno
            body = "\n".join(lines[start - 1 : end])
            is_test = path.startswith("tests/") and func.name.startswith("test_")
            key = facts.add(
                Node(
                    f"function:{path}::{name}",
                    "Test" if is_test else "Function",
                    name,
                    path,
                    start,
                    end,
                    body,
                )
            )
            by_name[func.name].append(key)
            facts.link(file_key, "DEFINES", key)
            for req in requirement_ids(body):
                facts.link(key, "MENTIONS", f"requirement:{req}")
            for method, url in _route_decorators(func):
                route = f"{method.upper()} {url}"
                facts.add(Node(f"route:{route}", "Route", route, path, start, end, f"route {route}"))
                facts.link(f"route:{route}", "HANDLED_BY", key)


def _route_decorators(func: Func) -> Iterator[tuple[str, str]]:
    for deco in func.decorator_list:
        if (
            isinstance(deco, ast.Call)
            and isinstance(deco.func, ast.Attribute)
            and deco.func.attr in HTTP
            and deco.args
            and isinstance(deco.args[0], ast.Constant)
        ):
            yield deco.func.attr, str(deco.args[0].value)


def _dependency_aliases(tree: ast.Module) -> dict[str, str]:
    """UserDep = Annotated[str, Depends(require_user)]  ->  {"UserDep": "require_user"}"""
    found: dict[str, str] = {}
    for item in tree.body:
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            for call in ast.walk(item.value):
                if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "Depends":
                    found[item.targets[0].id] = getattr(call.args[0], "id", "")
    return found


def match_route(method: str, url: str, routes: list[list[str]]) -> str | None:
    """A literal path wins over a pattern: /checkout/overview before /checkout/{x}."""
    url = url.split("?")[0]
    for route_method, pattern in sorted(routes, key=lambda r: r[1].count("{")):
        if route_method == method and re.fullmatch(re.sub(r"\{\w+\}", "[^/]+", pattern), url):
            return f"route:{method} {pattern}"
    return None


def _relations(
    key: str,
    path: str,
    func: Func,
    facts: Facts,
    by_name: dict[str, list[str]],
    routes: list[list[str]],
    aliases: dict[str, str],
) -> None:
    in_tests = path.startswith("tests/")
    arguments = func.args.posonlyargs + func.args.args + func.args.kwonlyargs
    for arg in arguments:
        dependency = aliases.get(getattr(arg.annotation, "id", ""))
        for target in by_name.get(dependency or "", []):
            facts.link(key, "DEPENDS_ON", target)
    for text in strings(func):
        if f"bug:{text}" in facts.nodes:
            facts.link(key, "CHECKS_BUG", f"bug:{text}")
        for table in WRITES.findall(text):
            if f"table:{table}" in facts.nodes:
                facts.link(key, "WRITES", f"table:{table}")
        for table in READS.findall(text):
            if f"table:{table}" in facts.nodes:
                facts.link(key, "READS", f"table:{table}")
        for test_id in TEST_ID.findall(text) if in_tests else ():
            facts.link(key, "CHECKS_TEST_ID", f"testid:{test_id}")
    for call in (c for c in ast.walk(func) if isinstance(c, ast.Call)):
        _call(key, call, facts, by_name, routes, in_tests=in_tests)


def _call(
    key: str,
    call: ast.Call,
    facts: Facts,
    by_name: dict[str, list[str]],
    routes: list[list[str]],
    *,
    in_tests: bool,
) -> None:
    attribute = isinstance(call.func, ast.Attribute)
    name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
    first = call.args[0].value if call.args and isinstance(call.args[0], ast.Constant) else None
    if in_tests and attribute and name in HTTP and isinstance(first, str):
        if route := match_route(name.upper(), first, routes):
            facts.link(key, "EXERCISES", route)
        return
    # One definition with this name: link it. Several: link none, a wrong edge is worse than a gap.
    # The receiver's type isn't known, so a method call is marked uncertain.
    targets = [t for t in by_name.get(name, []) if ("." in t.split("::")[1]) == attribute]
    if len(targets) == 1 and targets[0] != key:
        facts.link(key, "CALLS", targets[0], certain=not attribute)
    literals = [text for arg in call.args for text in strings(arg)]
    for text in literals:
        if text.endswith(".html"):
            facts.link(key, "RENDERS", f"template:{text}")
        elif name == "_see_other" and (route := match_route("GET", text, routes)):
            facts.link(key, "REDIRECTS_TO", route)
    for keyword in call.keywords:  # HTTPException(303, headers={"Location": "/login"})
        if keyword.arg == "headers":
            for text in strings(keyword.value):
                if route := match_route("GET", text, routes):
                    facts.link(key, "REDIRECTS_TO", route)
