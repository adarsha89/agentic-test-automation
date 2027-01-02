import argparse
import sys

from app_knowledge.agent import ask, build, default_backend, make_agent, make_model
from app_knowledge.answer import locate, problems
from app_knowledge.app_map import app_map
from app_knowledge.config import HARNESS_ROOT, get_settings
from app_knowledge.facts import Facts
from app_knowledge.graph import KnowledgeGraph, connect, load_facts
from app_knowledge.guard import target_unchanged
from app_knowledge.index import build_facts, read_sources, sha
from app_knowledge.workflows import add_workflows, read_workflows


def _facts(sources: dict[str, str]) -> Facts:
    facts = build_facts(sources)
    add_workflows(facts, read_workflows(HARNESS_ROOT / "workflows"))
    return facts


def main() -> int:
    parser = argparse.ArgumentParser(prog="app-knowledge")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="rebuild the graph from target_app")
    commands.add_parser("map", help="print the app's pages, elements and journeys; needs no Neo4j")
    commands.add_parser("ask", help="answer one question with checked citations").add_argument("question")
    commands.add_parser("build", help="write or refresh one page in knowledge/").add_argument("topic")
    args = parser.parse_args()

    settings = get_settings()
    if args.command == "map":  # before connect(): works without the database
        with target_unchanged(settings.target_dir):
            print(app_map(_facts(read_sources(settings.target_dir))))
        return 0

    with target_unchanged(settings.target_dir), connect(settings) as driver:
        sources = read_sources(settings.target_dir)
        if args.command == "index":
            facts = _facts(sources)
            load_facts(driver, facts)
            print(f"indexed {len(sources)} files: {len(facts.nodes)} nodes, {len(facts.edges)} edges")
            return 0

        graph = KnowledgeGraph(driver, timeout_s=settings.query_timeout_s, max_rows=settings.max_rows)
        if graph.file_hashes() != {path: sha(text) for path, text in sources.items()}:
            print("The graph is missing or out of date. Run: app-knowledge index", file=sys.stderr)
            return 3
        agent = make_agent(make_model(settings), graph, default_backend(settings), args.command)
        if args.command == "build":
            if build(agent, args.topic, HARNESS_ROOT / "knowledge"):
                print("Saved in knowledge/. Review the diff.")
                return 0
            print("No page was written.", file=sys.stderr)
            return 4
        answer = ask(agent, args.question)
        if answer is None:
            print("The agent ended without an answer.", file=sys.stderr)
            return 4
        print(answer.answer)
        for c in answer.citations:
            line = locate(c, settings.target_dir)
            if isinstance(line, int):
                print(f"  {c.path}:{line}  {c.quote.strip()}")
        for gap in answer.gaps:
            print(f"  gap: {gap}")
        found = problems(answer, settings.target_dir)
        for problem in found:
            print(f"UNVERIFIED {problem}", file=sys.stderr)
        return 5 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
