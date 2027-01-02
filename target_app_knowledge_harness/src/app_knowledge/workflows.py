"""Customer workflows: ordered steps written by a person, checked against the facts."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app_knowledge.facts import Facts, Node


class WorkflowError(ValueError):
    pass


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored

    name: str
    page: str
    element: str
    next_page: str
    expects: str
    needs: str = ""
    writes: list[str] = Field(default_factory=list)


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str  # the file name
    name: str
    goal: str
    steps: list[Step] = Field(min_length=1)


def read_workflows(folder: Path) -> list[Workflow]:
    return [
        Workflow(slug=file.stem, **tomllib.loads(file.read_text("utf-8")))
        for file in sorted(folder.glob("*.toml"))
    ]


def _follow(facts: Facts, sources: set[str], *types: str) -> set[str]:
    return {e.target for e in facts.edges if e.source in sources and e.type in types}


def _names(facts: Facts, keys: set[str]) -> list[str]:
    return sorted(facts.nodes[key].name for key in keys)


def _check(step: Step, facts: Facts) -> tuple[set[str], list[str]]:
    """The routes the step calls, and everything in it that doesn't match the app."""
    element = f"element:{step.element}"
    if element not in facts.nodes:
        return set(), [f"no element {step.element!r}"]
    found = []
    page = {f"template:{step.page}"}
    if element not in _follow(facts, page | _follow(facts, page, "EXTENDS"), "HAS_ELEMENT"):
        found.append(f"{step.element!r} isn't on {step.page}")

    routes = _follow(facts, {element}, "LINKS_TO", "SUBMITS_TO")
    handlers = _follow(facts, routes, "HANDLED_BY")
    redirected = _follow(facts, _follow(facts, handlers, "REDIRECTS_TO"), "HANDLED_BY")
    pages = _names(facts, _follow(facts, handlers | redirected, "RENDERS"))
    if step.next_page not in pages:
        found.append(f"leads to {pages}, not {step.next_page}")

    called = set(handlers)
    while new := _follow(facts, called, "CALLS") - called:
        called |= new
    writes = _names(facts, _follow(facts, called, "WRITES"))
    if sorted(step.writes) != writes:
        found.append(f"writes {writes}, not {sorted(step.writes)}")
    return routes, found


def add_workflows(facts: Facts, workflows: list[Workflow]) -> None:
    """Adds nothing unless every workflow matches the app."""
    problems: list[str] = []
    nodes: list[Node] = []
    links: list[tuple[str, str, str]] = []
    for workflow in workflows:
        key = f"workflow:{workflow.slug}"
        nodes.append(Node(key, "Workflow", workflow.name, text=workflow.goal))
        previous: Step | None = None
        for number, step in enumerate(workflow.steps, 1):
            step_key = f"step:{workflow.slug}/{number:02d}"  # sorting by key gives the order
            routes, found = _check(step, facts)
            if previous and previous.next_page != step.page:
                found.append(f"starts on {step.page}, but the step before ends on {previous.next_page}")
            problems += [f"{step_key} {step.name}: {problem}" for problem in found]
            text = f"Page: {step.page}. Needs: {step.needs or 'nothing'}. Expects: {step.expects}."
            nodes.append(Node(step_key, "Step", step.name, text=text))
            links.append((key, "HAS_STEP", step_key))
            links.append((step_key, "USES", f"element:{step.element}"))
            links += [(step_key, "CALLS_ROUTE", route) for route in routes]
            previous = step
    if problems:
        raise WorkflowError("workflows don't match the app:\n" + "\n".join(problems))
    for node in nodes:
        facts.add(node)
    for source, type_, target in links:
        facts.link(source, type_, target)
