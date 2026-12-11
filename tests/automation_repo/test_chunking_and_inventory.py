"""What each file declares, its chunks, and the RepoProfile built from them (pure)."""

from pathlib import Path

import pytest

from agentic_qa.automation_repo.chunking import analyze, chunks
from agentic_qa.automation_repo.inventory import build_profile, folders_by_kind, profile_text
from tests.automation_repo.conftest import DATA

FILES = {
    "with_tests": [
        "README.md",
        "data/users.json",
        "fixtures/index.ts",
        "package.json",
        "pages/base.page.ts",
        "pages/login.page.ts",
        "playwright.config.ts",
        "tests/login.spec.ts",
        "tsconfig.json",
        "utils/url.ts",
    ],
    "framework_only": [
        "README.md",
        "package.json",
        "pages/base.page.ts",
        "playwright.config.ts",
        "tsconfig.json",
        "utils/url.ts",
    ],
}


def _infos(name: str) -> list:  # type: ignore[type-arg]
    root = DATA / name
    return [analyze(p, (root / p).read_bytes()) for p in FILES[name]]


def _read(name: str, path: str) -> bytes:
    return (DATA / name / path).read_bytes()


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("pages/login.page.ts", "page_object"),
        ("pages/base.page.ts", "page_object"),
        ("fixtures/index.ts", "fixture"),
        ("tests/login.spec.ts", "spec"),
        ("playwright.config.ts", "config"),
        ("tsconfig.json", "config"),
        ("package.json", "config"),
        ("data/users.json", "data"),
        ("utils/url.ts", "helper"),
        ("README.md", "docs"),
    ],
)
def test_each_file_gets_a_kind(path: str, kind: str) -> None:
    assert analyze(path, _read("with_tests", path)).kind == kind


def test_a_page_object_declares_its_public_members_only() -> None:
    info = analyze("pages/login.page.ts", _read("with_tests", "pages/login.page.ts"))
    [cls] = info.classes
    assert (cls.name, cls.base) == ("LoginPage", "BasePage")
    assert cls.members == ("path", "username", "password", "signIn", "login")  # not `hidden`


def test_fixtures_are_the_keys_passed_to_extend() -> None:
    info = analyze("fixtures/index.ts", _read("with_tests", "fixtures/index.ts"))
    assert info.fixtures == ("loginPage", "demoUser")


def test_a_spec_gives_one_chunk_per_test_with_its_describe_and_tags() -> None:
    info = analyze("tests/login.spec.ts", _read("with_tests", "tests/login.spec.ts"))
    assert info.tests == ("Login > valid login shows products",)
    assert info.tags == ("smoke",)
    [chunk] = chunks(info, "team-repo")
    assert chunk.id == "tests/login.spec.ts#L4-L8"
    assert chunk.text.startswith(
        "// team-repo/tests/login.spec.ts:L4-L8 (spec)\n// Login > valid login shows products\n"
    )


def test_markdown_is_chunked_by_heading() -> None:
    info = analyze("README.md", _read("with_tests", "README.md"))
    assert [u.title for u in info.units] == ["Framework", "Conventions"]


def test_a_long_file_is_chunked_by_top_level_declaration() -> None:
    src = "import x from 'y';\n" + "".join(
        f"export function f{i}(): number {{\n  return {i};\n}}\n" for i in range(20)
    )
    info = analyze("utils/many.ts", src.encode())
    assert len(info.units) == 20  # the import is not a chunk
    assert info.units[0].title == "utils/many.ts L2"


def test_a_repo_with_tests_is_profiled() -> None:
    profile = build_profile("https://example/repo.git", "a" * 40, _infos("with_tests"))
    assert profile.kind == "has_tests"
    [page] = profile.pages  # BasePage is the framework's, not a page of the app
    assert (page.path, page.name, page.base) == ("pages/login.page.ts", "LoginPage", "BasePage")
    assert [(f.path, f.names) for f in profile.fixtures] == [
        ("fixtures/index.ts", ("loginPage", "demoUser"))
    ]
    assert [(s.path, s.tags) for s in profile.specs] == [("tests/login.spec.ts", ("smoke",))]
    assert profile.framework_files == (
        "README.md",
        "fixtures/index.ts",
        "package.json",
        "pages/base.page.ts",
        "playwright.config.ts",
        "tsconfig.json",
    )
    assert profile.symbols("pages/login.page.ts") >= {"LoginPage", "login", "signIn"}
    assert folders_by_kind(profile) == {
        "page_object": {"pages"},
        "fixture": {"fixtures"},
        "spec": {"tests"},
    }


def test_a_framework_only_repo_has_no_pages_fixtures_or_specs() -> None:
    profile = build_profile("https://example/repo.git", "a" * 40, _infos("framework_only"))
    assert profile.kind == "framework_only"
    assert (profile.pages, profile.fixtures, profile.specs) == ((), (), ())
    assert "pages/base.page.ts" in profile.framework_files  # its conventions are still known


def test_profile_text_lists_everything_the_repo_has() -> None:
    text = profile_text(build_profile("u", "a" * 40, _infos("with_tests")))
    assert "kind: has_tests" in text
    assert (
        "- pages/login.page.ts: class LoginPage extends BasePage "
        "(members: path, username, password, signIn, login)" in text
    )
    assert "- fixtures/index.ts: loginPage, demoUser" in text
    assert "- tests/login.spec.ts [@smoke]: Login > valid login shows products" in text


def test_data_files_on_disk_match_the_list() -> None:
    for name, files in FILES.items():
        on_disk = sorted(
            str(p.relative_to(DATA / name)) for p in (DATA / name).rglob("*") if p.is_file()
        )
        assert on_disk == files, name


def test_never_reads_outside_bytes_it_was_given(tmp_path: Path) -> None:
    # analyze is pure: a path is only a label
    info = analyze("../../etc/passwd.ts", b"export const a = 1;\n")
    assert info.kind == "helper" and info.units[0].text == "export const a = 1;\n"
