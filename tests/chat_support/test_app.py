"""The Streamlit page through AppTest: real page and ask(), scripted sources and model."""

from collections.abc import Iterator
from typing import Any

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from streamlit import config
from streamlit.testing.v1 import AppTest

from agentic_qa.config import PROJECT_ROOT
from chat_support.sources import Source
from tests.fakes import ToolCallingFake, fake_model
from tests.knowledge.fakes import FakeRetriever, chunk

APP = PROJECT_ROOT / "src" / "ai-chat-support-to-fetch-app-info" / "app.py"


class Page:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.retriever = FakeRetriever(default=[chunk("notes.txt", "Tax is 8 %", source="files")])
        self.sources = [Source("files", self.retriever, 35), Source("gone", problem="no index")]
        self.opened = 0
        monkeypatch.setattr("chat_support.sources.open_all", self._open)
        self._patch = monkeypatch
        self.at = AppTest.from_file(APP, default_timeout=20)

    def _open(self, _settings: Any) -> list[Source]:
        self.opened += 1
        return self.sources

    def answers(self, *texts: str) -> ToolCallingFake:
        model = fake_model(*(AIMessage(t) for t in texts))
        self._patch.setattr("agentic_qa.llm.get_chat_model", lambda *_: model)
        return model

    def ask(self, question: str) -> AppTest:
        return self.at.chat_input[0].set_value(question).run()


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> Iterator[Page]:
    st.cache_resource.clear()
    before = config.get_option("server.address")
    config.set_option("server.address", "127.0.0.1")  # AppTest doesn't read config.toml
    yield Page(monkeypatch)
    config.set_option("server.address", before)
    st.cache_resource.clear()


def test_the_sidebar_shows_every_source_and_its_state(page: Page) -> None:
    page.answers()
    at = page.at.run()
    assert not at.exception
    assert at.multiselect[0].options == ["files"]
    assert any("files: 35 chunks" in c.value for c in at.sidebar.caption)
    assert [w.value for w in at.sidebar.warning] == ["gone: no index"]


def test_an_answer_with_its_source_stays_on_the_page(page: Page) -> None:
    page.answers("Tax is 8 % of $9.99 [S1]")
    page.at.run()
    at = page.ask("What is the tax?")
    for _ in range(2):  # right after the answer, and on the next rerun
        assert not at.exception
        assert r"Tax is 8 % of \$9.99 [S1]" in [m.value for m in at.markdown]
        assert at.expander[0].label == "Sources (1)"
        assert at.code[0].value == "Tax is 8 %"
        at = at.run()


def test_a_second_question_is_a_follow_up_until_a_new_conversation(page: Page) -> None:
    model = page.answers("8 % [S1]", "Tax on two mugs?", "More [S1]", "Again [S1]")
    page.at.run()
    page.ask("Tax?")
    page.ask("for two?")
    assert [q for q, _ in page.retriever.seen] == ["Tax?", "Tax on two mugs?"]

    page.at.button[1].click().run()
    assert len(page.at.chat_message) == 0
    page.ask("Tax?")
    assert len(model.calls) == 4  # no rewrite call: the history is gone


def test_uncited_and_invented_citations_are_flagged(page: Page) -> None:
    page.answers("It is 8 %.", "q", "It is 8 % [S7].")
    page.at.run()
    assert "cites no source" in page.ask("Tax?").main.warning[0].value
    assert any("don't exist: S7" in w.value for w in page.ask("Sure?").main.warning)


def test_reload_opens_the_sources_again(page: Page) -> None:
    page.answers()
    page.at.run()
    page.at.run()
    assert page.opened == 1  # cached between reruns
    page.sources.append(Source("added", FakeRetriever(), 3))
    at = page.at.button[0].click().run()
    assert page.opened == 2
    assert at.multiselect[0].options == ["files", "added"]
    assert at.multiselect[0].value == ["files", "added"]  # a new source is searched at once


def test_only_the_chosen_sources_are_searched(page: Page) -> None:
    other = FakeRetriever(default=[chunk("repo.ts")])
    page.sources.append(Source("repo", other, 5))
    page.answers("x [S1]")
    page.at.run()
    page.at.multiselect[0].set_value(["repo"]).run()
    page.ask("Tax?")
    assert (len(page.retriever.seen), len(other.seen)) == (0, 1)


def test_it_refuses_to_run_on_the_network(page: Page) -> None:
    config.set_option("server.address", "0.0.0.0")  # noqa: S104
    at = page.at.run()
    assert "no login" in at.error[0].value
    assert len(at.chat_input) == 0


def test_bad_settings_never_show_a_secret(page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-very-secret")
    monkeypatch.setenv("APP_LLM_PROVIDER", "openai")  # its key is missing
    at = page.at.run()
    assert "requires its API key" in at.error[0].value
    assert "sk-very-secret" not in at.error[0].value


def test_nothing_connected_says_what_to_set(page: Page) -> None:
    page.sources = []
    page.answers()
    assert "APP_KNOWLEDGE_SOURCES_FILE" in page.at.run().info[0].value
