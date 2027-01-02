"""Facts -> a short map of the app for a browser agent. Navigation only: no code, bugs or tests."""

from app_knowledge.facts import Facts


def app_map(facts: Facts) -> str:
    def out(key: str, *types: str) -> list[str]:
        return sorted(e.target for e in facts.edges if e.source == key and e.type in types)

    urls: dict[str, set[str]] = {}  # template -> the URLs that show it
    for route in (n for n in facts.nodes.values() if n.kind == "Route" and n.name.startswith("GET ")):
        for handler in out(route.key, "HANDLED_BY"):
            for template in out(handler, "RENDERS"):
                urls.setdefault(template, set()).add(route.name.removeprefix("GET "))

    lines: list[str] = []
    for page in sorted((n for n in facts.nodes.values() if n.kind == "Template"), key=lambda n: n.name):
        lines.append(f"\nPage {page.name}: {', '.join(sorted(urls.get(page.key, set()))) or 'shared layout'}")
        for key in out(page.key, "HAS_ELEMENT"):
            goes = [facts.nodes[r].name for r in out(key, "LINKS_TO", "SUBMITS_TO")]
            lines.append(f"- {facts.nodes[key].name}" + (f" -> {', '.join(goes)}" if goes else ""))
    for flow in (n for n in facts.nodes.values() if n.kind == "Workflow"):
        lines.append(f"\nJourney: {flow.name}")
        for number, step in enumerate(out(flow.key, "HAS_STEP"), 1):
            used = ", ".join(facts.nodes[e].name for e in out(step, "USES"))
            lines.append(f"{number}. {facts.nodes[step].name}: {used}")
    return "\n".join(lines).strip()
