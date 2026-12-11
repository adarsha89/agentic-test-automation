"""The RepoProfile: what the automation repo HAS, built by code from the checkout.

Retrieval finds what is *similar* to a scenario; this finds what *exists*. The analysis is
checked against it (a plan can't reuse a class that isn't there), and its framework files
are always shown to the model, so a framework-only repo's conventions (base page, config,
fixtures) are known even when no search hit points at them.
"""

from collections.abc import Sequence

from agentic_qa.automation_repo.chunking import ClassInfo, FileInfo
from agentic_qa.state import RepoFixture, RepoPageObject, RepoProfile, RepoSpec

README = "README.md"


def base_classes(infos: Sequence[FileInfo]) -> set[str]:
    """Classes other page classes extend, plus abstract ones and Base*: the framework's
    building blocks, not pages of the app under test."""
    classes = [c for i in infos for c in i.classes]
    extended = {c.base for c in classes if c.base}
    return {c.name for c in classes if c.name in extended or c.abstract} | {
        c.name for c in classes if c.name.startswith("Base")
    }


def _page_objects(info: FileInfo, bases: set[str]) -> list[RepoPageObject]:
    def is_page(c: ClassInfo) -> bool:
        return c.name not in bases and (
            c.name.endswith("Page") or c.base.endswith("Page") or c.base in bases
        )

    return [
        RepoPageObject(path=info.path, name=c.name, base=c.base, members=c.members)
        for c in info.classes
        if is_page(c)
    ]


def build_profile(url: str, commit: str, infos: Sequence[FileInfo]) -> RepoProfile:
    bases = base_classes(infos)
    pages = [p for i in infos for p in _page_objects(i, bases)]
    fixtures = [RepoFixture(path=i.path, names=i.fixtures) for i in infos if i.fixtures]
    specs = [RepoSpec(path=i.path, titles=i.tests, tags=i.tags) for i in infos if i.tests]
    framework = [
        i.path
        for i in infos
        if i.kind == "config"
        or i.path == README
        or i.fixtures
        or any(c.name in bases for c in i.classes)
    ]
    kind = "has_tests" if (pages or fixtures or specs) else "framework_only"
    return RepoProfile(
        url=url,
        commit=commit,
        kind=kind,
        files=tuple(i.path for i in infos),
        pages=tuple(pages),
        fixtures=tuple(fixtures),
        specs=tuple(specs),
        framework_files=tuple(sorted(framework)),
    )


def folders_by_kind(profile: RepoProfile) -> dict[str, set[str]]:
    """kind -> the top-level folders the repo already keeps that kind in."""

    def top(path: str) -> str:
        return path.split("/", 1)[0] if "/" in path else ""

    return {
        "page_object": {top(p.path) for p in profile.pages},
        "fixture": {top(f.path) for f in profile.fixtures},
        "spec": {top(s.path) for s in profile.specs},
    }


def profile_text(profile: RepoProfile, max_specs: int = 40) -> str:
    """A compact rendering for the model: every page object and fixture, spec titles capped."""
    lines = [
        f"repo: {profile.url} @ {profile.commit[:12]}",
        f"kind: {profile.kind}",
        "framework files: " + (", ".join(profile.framework_files) or "none"),
        "page objects:" if profile.pages else "page objects: none",
    ]
    lines += [
        f"- {p.path}: class {p.name}"
        + (f" extends {p.base}" if p.base else "")
        + (f" (members: {', '.join(p.members)})" if p.members else "")
        for p in profile.pages
    ]
    lines.append("fixtures:" if profile.fixtures else "fixtures: none")
    lines += [f"- {f.path}: {', '.join(f.names)}" for f in profile.fixtures]
    lines.append("specs:" if profile.specs else "specs: none")
    for s in profile.specs[:max_specs]:
        tags = f" [{', '.join('@' + t for t in s.tags)}]" if s.tags else ""
        lines.append(f"- {s.path}{tags}: " + "; ".join(s.titles))
    if len(profile.specs) > max_specs:
        lines.append(f"- ... and {len(profile.specs) - max_specs} more spec files")
    return "\n".join(lines)
