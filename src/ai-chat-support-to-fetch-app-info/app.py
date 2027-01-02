"""The chat page:

uv run streamlit run src/ai-chat-support-to-fetch-app-info/app.py
"""

import streamlit as st
from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from agentic_qa import llm
from agentic_qa.config import Settings, get_settings
from chat_support import answer, sources
from chat_support.render import to_markdown

MAX_QUESTION_CHARS = 1000

st.set_page_config(page_title="Support chat", page_icon="💬")

if st.get_option("server.address") not in ("127.0.0.1", "localhost", "::1"):
    st.error("This app has no login, so it only runs on this machine: set server.address.")
    st.stop()


@st.cache_resource(show_spinner="Opening the sources…")
def open_sources(_settings: Settings) -> list[sources.Source]:
    return sources.open_all(_settings)


@st.cache_resource
def chat_model(_settings: Settings) -> BaseChatModel:
    # The requirement agent's model: it follows USE_OLLAMA_MODEL and USE_CLAUDE_CLI_MODEL.
    # A chat entry in MODEL_AGENTS would make every workflow run open one more model.
    return llm.get_chat_model(_settings, "requirement")


def reload_sources() -> None:
    get_settings.cache_clear()  # .env.local may have changed too
    open_sources.clear()
    chat_model.clear()


def new_conversation() -> None:
    st.session_state.turns = []


def show(reply: answer.Reply) -> None:
    if reply.kind == "error":
        st.error(to_markdown(reply.text))
    else:
        st.markdown(to_markdown(reply.text))
    if reply.failed:
        st.warning(f"Not searched: {', '.join(reply.failed)}")
    if reply.unknown:
        st.warning(f"The answer cites sources that don't exist: {', '.join(reply.unknown)}")
    if reply.kind == "answer" and not reply.cited:
        st.warning("The answer cites no source: check it before you rely on it.")
    if reply.used:
        with st.expander(f"Sources ({len(reply.used)})"):
            for e in reply.used:
                updated = f" · updated {e.chunk.updated}" if e.chunk.updated else ""
                # st.text, never Markdown: this is another document's text
                st.text(
                    f"[{e.label}] {e.chunk.source_id}\n"
                    f"{e.chunk.source} · {e.chunk.source_type}{updated}"
                )
                st.code(e.chunk.text, language=None, wrap_lines=True)


try:
    settings = get_settings()
except ValidationError as exc:
    # never str(exc): it prints the input values, API keys included
    problems = "; ".join(str(e["msg"]) for e in exc.errors(include_input=False, include_url=False))
    fields = ", ".join(str(e["loc"][0]) for e in exc.errors(include_input=False) if e["loc"])
    st.error(f"The settings in .env / .env.local are not valid. {problems} {fields}")
    get_settings.cache_clear()
    st.stop()

turns: list[tuple[str, answer.Reply]] = st.session_state.setdefault("turns", [])
connected = open_sources(settings)

with st.sidebar:
    st.header("Sources")
    usable = [s.name for s in connected if s.retriever]
    chosen = st.multiselect("Search in", usable, default=usable)
    for s in connected:
        if s.retriever:
            st.caption(f"✅ {s.name}: {s.chunks} chunks")
        else:
            st.warning(f"{s.name}: {s.problem}")
    st.button("Reload sources", on_click=reload_sources)
    st.button("New conversation", on_click=new_conversation)
    provider, model_name = settings.model_for("requirement")
    st.caption(
        "Answers: the local claude CLI"
        if settings.use_claude_cli_model
        else f"Answers: {provider} / {model_name}"
    )

st.title("Support chat")
if not connected:
    st.info("No source is connected: set APP_KNOWLEDGE_SOURCES_FILE in .env.local.")
    st.stop()

for old_question, old_reply in turns:
    with st.chat_message("user"):
        st.text(old_question)
    with st.chat_message("assistant"):
        show(old_reply)

question = st.chat_input(
    "Ask about the app or its tests", max_chars=MAX_QUESTION_CHARS, disabled=not chosen
)
if question and question.strip():
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching…"):
            # an outage is not something the next question should build on
            history = [answer.Turn(q, r.text) for q, r in turns if r.kind != "error"]
            selected = [s for s in connected if s.name in chosen]
            reply = answer.ask(
                question.strip(),
                history,
                selected,
                chat_model(settings),
                app_name=settings.target_app_name,
            )
        show(reply)
    turns.append((question, reply))
