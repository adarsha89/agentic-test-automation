"""One question -> one checked Reply.

    rewrite a follow-up -> search -> model answers from the evidence -> check the citations

Code searches, always: the model gets no tools, so retrieved text can't make it do anything.
ask() never raises for a failing model or source; the Reply says what went wrong.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agentic_qa.agents.messages import block
from agentic_qa.knowledge.retriever import MAX_CHUNK_CHARS, MAX_QUERY_CHARS, KnowledgeChunk
from chat_support.prompts import ANSWER, NOT_FOUND, REWRITE
from chat_support.sources import Source, search_all

log = logging.getLogger(__name__)

HISTORY_TURNS = 3  # question + answer pairs the model sees: the last 6 messages
MAX_ERROR_CHARS = 300
# [S1], and what models also write: [S1, S2] or [S1; S2]
_CITATION = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")

# After the question, where small models still follow it: from the system prompt alone,
# qwen2.5:14b gave one side of a contradiction without a warning (2026-12-12).
REMINDER = (
    "First compare every evidence item about this question, one by one. If any two of them "
    'contradict each other, your answer starts with "The sources disagree:" and gives both '
    "versions with their citations. Otherwise answer every part of the question, with "
    "citations."
)

Kind = Literal["answer", "not_found", "error"]


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


@dataclass(frozen=True)
class Evidence:
    label: str  # S1, S2 …: the only names the model may cite
    chunk: KnowledgeChunk


@dataclass(frozen=True)
class Reply:
    kind: Kind
    text: str
    query: str = ""  # what was searched: differs from the question for a follow-up
    evidence: tuple[Evidence, ...] = ()
    cited: tuple[str, ...] = ()  # labels that exist in `evidence`
    unknown: tuple[str, ...] = ()  # labels the model made up
    failed: tuple[str, ...] = ()  # sources that could not be searched

    @property
    def used(self) -> tuple[Evidence, ...]:
        return tuple(e for e in self.evidence if e.label in self.cited)


def citations(text: str) -> list[str]:
    """Labels in order of first use."""
    found = [label for group in _CITATION.findall(text) for label in re.findall(r"S\d+", group)]
    return list(dict.fromkeys(found))


def _about(c: KnowledgeChunk) -> str:
    parts = [c.source_type, f"from {c.source}" if c.source else ""]
    parts.append(f"updated {c.updated}" if c.updated else "")
    return ", ".join(p for p in parts if p)


def evidence_text(evidence: Sequence[Evidence]) -> str:
    return "\n\n".join(
        f"[{e.label}] {e.chunk.source_id} ({_about(e.chunk)})\n{e.chunk.text[:MAX_CHUNK_CHARS]}"
        for e in evidence
    )


def _recent(history: Sequence[Turn]) -> list[Turn]:
    # old labels point at old evidence: [S1] means something else in this question
    return [Turn(t.question, _CITATION.sub("", t.answer)) for t in history[-HISTORY_TURNS:]]


def rewrite(
    question: str, history: Sequence[Turn], model: BaseChatModel, app: Mapping[str, str] = {}
) -> str:
    """A follow-up ("and for guests?") as a question that can be searched on its own."""
    if not history:
        return question
    talk = "\n".join(f"user: {t.question}\nassistant: {t.answer}" for t in _recent(history))
    messages = [
        SystemMessage(REWRITE.render(app).text),
        HumanMessage(f"{block('conversation', talk)}\n{block('question', question)}"),
    ]
    try:
        query = " ".join(model.invoke(messages).text.split())
    except Exception as exc:  # the original question is still worth a search
        log.warning("follow-up not rewritten: %s", exc)
        return question
    return query if 0 < len(query) <= MAX_QUERY_CHARS else question


def answer_messages(
    question: str,
    history: Sequence[Turn],
    evidence: Sequence[Evidence],
    app: Mapping[str, str] = {},
) -> list[BaseMessage]:
    """Evidence goes in the last message only; the system prompt never changes."""
    messages: list[BaseMessage] = [SystemMessage(ANSWER.render(app).text)]
    for t in _recent(history):
        messages += [HumanMessage(t.question), AIMessage(t.answer)]
    last = [block("evidence", evidence_text(evidence)), block("question", question), REMINDER]
    return [*messages, HumanMessage("\n".join(last))]


def ask(
    question: str,
    history: Sequence[Turn],
    sources: Sequence[Source],
    model: BaseChatModel,
    *,
    app_name: str | None = None,
) -> Reply:
    app = {"target_app_name": app_name} if app_name else {}
    if not any(s.retriever for s in sources):
        names = tuple(s.name for s in sources)
        return Reply("error", "No source can be searched. See the sidebar.", failed=names)
    query = rewrite(question, history, model, app)
    found = search_all(sources, query[:MAX_QUERY_CHARS])
    if not found.searched:  # an outage must not look like missing information
        text = "The sources could not be searched. Is Ollama running? It embeds every question."
        return Reply("error", text, query, failed=found.failed)
    if not found.chunks:
        return Reply("not_found", NOT_FOUND, query, failed=found.failed)
    evidence = tuple(Evidence(f"S{n}", c) for n, c in enumerate(found.chunks, start=1))
    try:
        text = model.invoke(answer_messages(question, history, evidence, app)).text.strip()
    except Exception as exc:
        log.exception("the model call failed")
        why = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
        return Reply("error", f"The model could not answer. {why}", query, failed=found.failed)
    if not text:
        return Reply("error", "The model returned an empty answer.", query, failed=found.failed)
    if text.startswith(NOT_FOUND):
        return Reply("not_found", NOT_FOUND, query, evidence, failed=found.failed)
    labels, known = citations(text), {e.label for e in evidence}
    return Reply(
        "answer",
        text,
        query,
        evidence,
        cited=tuple(x for x in labels if x in known),
        unknown=tuple(x for x in labels if x not in known),
        failed=found.failed,
    )
