"""TypeScript and Markdown -> chunks, and what each file declares (tree-sitter, no regex
guessing at structure).

Chunking is ported from the AI Knowledge Assistant (app/ingestion/loaders/code.py): a spec
gives one chunk per test(...) call, any other file one chunk per top-level declaration, and a
small file stays whole. New here: every file gets a `kind` (spec, page_object, fixture,
config, data, helper, docs) and the names it declares, which inventory.py turns into the
RepoProfile that the analysis is checked against.
"""

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import tree_sitter_typescript as ts_typescript
from tree_sitter import Language, Node, Parser

WHOLE_FILE_MAX_LINES = 40  # smaller files stay one chunk
MAX_CHUNK_CHARS = 6000  # a longer declaration is cut (embedding models have a limit)
_TEST_CALLS = frozenset({"test", "it", "test.only", "test.skip", "test.fixme", "test.fail"})
_DESCRIBE_CALLS = frozenset(
    {"test.describe", "describe", "test.describe.serial", "test.describe.parallel"}
)
_TAG = re.compile(r"""['"`]@([A-Za-z0-9][A-Za-z0-9_-]*)['"`]""")
_MD_HEADING = re.compile(r"^#{1,2} ", re.MULTILINE)
_CONFIG_NAMES = re.compile(
    r"^(playwright|eslint|prettier|vitest|jest)\.config\.[cm]?[jt]s$|^tsconfig.*\.json$"
    r"|^package\.json$|^\.eslintrc.*$"
)
_LANGUAGE = Language(ts_typescript.language_typescript())


@dataclass(frozen=True)
class Unit:
    title: str
    start: int  # 1-based, inclusive
    end: int
    text: str


@dataclass(frozen=True)
class ClassInfo:
    name: str
    base: str  # "" when it extends nothing
    members: tuple[str, ...]  # public fields and methods, in order
    abstract: bool = False


@dataclass(frozen=True)
class FileInfo:
    """What one file declares; `kind` is decided from it and the path."""

    path: str
    kind: str
    classes: tuple[ClassInfo, ...] = ()
    fixtures: tuple[str, ...] = ()  # names in base.extend<…>({ … })
    tests: tuple[str, ...] = ()  # test titles ("describe > title")
    tags: tuple[str, ...] = ()
    units: tuple[Unit, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class Chunk:
    id: str  # "<path>#L<start>-L<end>": what the analysis cites as evidence
    path: str
    kind: str
    title: str
    text: str
    start: int
    end: int
    symbols: tuple[str, ...]


def _parser() -> Parser:
    return Parser(_LANGUAGE)


def _text(node: Node | None, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", "replace") if node else ""


def _call_name(node: Node, src: bytes) -> str:
    return _text(node.child_by_field_name("function"), src)


def _first_arg(node: Node, src: bytes) -> str:
    args = node.child_by_field_name("arguments")
    if args is None or not args.named_children:
        return ""
    return _text(args.named_children[0], src).strip("'\"`")


def _unit(node: Node, src: bytes, title: str) -> Unit:
    return Unit(title, node.start_point.row + 1, node.end_point.row + 1, _text(node, src))


def _tests(root: Node, src: bytes) -> list[Unit]:
    found: list[Unit] = []

    def walk(node: Node, describe: str) -> None:
        if node.type == "call_expression":
            name = _call_name(node, src)
            if name in _DESCRIBE_CALLS:
                describe = _first_arg(node, src)
            elif name in _TEST_CALLS:
                title = _first_arg(node, src)
                found.append(_unit(node, src, f"{describe} > {title}" if describe else title))
                return
        for child in node.children:
            walk(child, describe)

    walk(root, "")
    return found


def _classes(root: Node, src: bytes) -> list[ClassInfo]:
    out: list[ClassInfo] = []

    def walk(node: Node) -> None:
        if node.type in ("class_declaration", "abstract_class_declaration"):
            base = ""
            for child in node.children:
                if child.type == "class_heritage":
                    for clause in child.children:
                        if clause.type == "extends_clause":
                            value = clause.child_by_field_name("value")
                            base = _text(value, src).split("<", 1)[0]
            members: list[str] = []
            body = node.child_by_field_name("body")
            for m in body.named_children if body else []:
                if m.type not in (
                    "method_definition",
                    "public_field_definition",
                    "abstract_method_signature",
                    "method_signature",
                ):
                    continue
                modifiers = {
                    _text(c, src) for c in m.children if c.type == "accessibility_modifier"
                }
                name_node = m.child_by_field_name("name")
                name = _text(name_node, src)
                if (
                    not name
                    or name == "constructor"
                    or modifiers & {"private", "protected"}
                    or (name_node is not None and name_node.type == "private_property_identifier")
                ):
                    continue
                members.append(name)
            out.append(
                ClassInfo(
                    name=_text(node.child_by_field_name("name"), src),
                    base=base,
                    members=tuple(dict.fromkeys(members)),
                    abstract=node.type == "abstract_class_declaration",
                )
            )
        for child in node.children:
            walk(child)

    walk(root)
    return out


def _fixtures(root: Node, src: bytes) -> list[str]:
    """Keys of the object passed to `<x>.extend(...)`: test.extend / base.extend fixtures."""
    names: list[str] = []

    def walk(node: Node) -> None:
        if node.type == "call_expression" and _call_name(node, src).endswith(".extend"):
            args = node.child_by_field_name("arguments")
            obj = args.named_children[0] if args and args.named_children else None
            if obj is not None and obj.type == "object":
                for prop in obj.named_children:
                    if prop.type == "pair":
                        names.append(_text(prop.child_by_field_name("key"), src).strip("'\""))
                    elif prop.type == "shorthand_property_identifier":
                        names.append(_text(prop, src))
                    elif prop.type == "method_definition":
                        names.append(_text(prop.child_by_field_name("name"), src))
        for child in node.children:
            walk(child)

    walk(root)
    return list(dict.fromkeys(n for n in names if n))


def _kind(path: str, classes: list[ClassInfo], fixtures: list[str], tests: list[Unit]) -> str:
    pure = PurePosixPath(path)
    top = pure.parts[0] if len(pure.parts) > 1 else ""
    if pure.suffix == ".md":
        return "docs"
    if _CONFIG_NAMES.match(pure.name) or top == "config":
        return "config"
    if tests or pure.name.endswith((".spec.ts", ".test.ts")):
        return "spec"
    if fixtures:
        return "fixture"
    if any(_is_page_class(c) for c in classes) or top == "pages":
        return "page_object"
    if top == "data" or pure.suffix == ".json":
        return "data"
    return "helper"


def _is_page_class(c: ClassInfo) -> bool:
    return c.name.endswith("Page") or c.base.endswith("Page")


def _markdown_units(path: str, text: str) -> list[Unit]:
    starts = [m.start() for m in _MD_HEADING.finditer(text)] or [0]
    if starts[0] != 0:
        starts.insert(0, 0)
    units: list[Unit] = []
    for i, start in enumerate(starts):
        part = text[start : starts[i + 1] if i + 1 < len(starts) else len(text)].strip()
        if not part:
            continue
        line = text.count("\n", 0, start) + 1
        heading = part.splitlines()[0].lstrip("# ").strip() if part.startswith("#") else path
        units.append(Unit(heading, line, line + part.count("\n"), part))
    return units


def analyze(path: str, raw: bytes) -> FileInfo:
    """One file -> what it declares, its kind and its chunks."""
    text = raw.decode("utf-8", "replace")
    if path.endswith(".md"):
        return FileInfo(path, "docs", units=tuple(_markdown_units(path, text)))
    if not path.endswith((".ts", ".tsx", ".mts", ".cts", ".js", ".mjs", ".cjs")):
        whole = Unit(path, 1, text.count("\n") + 1, text)
        return FileInfo(path, _kind(path, [], [], []), units=(whole,))
    root = _parser().parse(raw).root_node
    tests = _tests(root, raw)
    classes = _classes(root, raw)
    fixtures = _fixtures(root, raw)
    lines = text.count("\n") + 1
    if tests:
        units = tests
    elif lines <= WHOLE_FILE_MAX_LINES:
        units = [Unit(path, 1, lines, text)]
    else:
        units = [
            _unit(n, raw, f"{path} L{n.start_point.row + 1}")
            for n in root.children
            if n.type not in ("import_statement", "comment")
        ]
    return FileInfo(
        path=path,
        kind=_kind(path, classes, fixtures, tests),
        classes=tuple(classes),
        fixtures=tuple(fixtures),
        tests=tuple(u.title for u in tests),
        tags=tuple(sorted(set(_TAG.findall(text)))),
        units=tuple(units),
    )


def chunks(info: FileInfo, repo_name: str) -> list[Chunk]:
    """The file's units as chunks, each with a header naming the repo, file and lines."""
    symbols = (
        *(c.name for c in info.classes),
        *(m for c in info.classes for m in c.members),
        *info.fixtures,
    )
    out: list[Chunk] = []
    for u in info.units:
        location = f"L{u.start}-L{u.end}"
        header = f"// {repo_name}/{info.path}:{location} ({info.kind})\n// {u.title}\n"
        out.append(
            Chunk(
                id=f"{info.path}#{location}",
                path=info.path,
                kind=info.kind,
                title=u.title,
                text=(header + u.text)[:MAX_CHUNK_CHARS],
                start=u.start,
                end=u.end,
                symbols=tuple(dict.fromkeys(symbols)),
            )
        )
    return out
