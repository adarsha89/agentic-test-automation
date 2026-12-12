"""The snapshot store (D85): keys, ordering, 'not this run', and the fallback."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentic_qa.config import Settings
from agentic_qa.execution.report import CapturedPage
from agentic_qa.snapshots.store import (
    execution_id,
    latest,
    old_pages_for,
    render,
    save,
    url_key,
)
from agentic_qa.state import TestOutcome, WorkflowState

OLD = '- button "Login" [ref=e9]'
NEW = '- button "Sign in" [ref=e9]'


def _page(
    aria: str, url: str = "http://127.0.0.1:8123/login", test: str = "SC-1: t"
) -> CapturedPage:
    return CapturedPage(test=test, url=url, title="Login | ShopFlow", aria=aria)


def _at(hour: int, run: str) -> str:
    return execution_id(run, datetime(2026, 12, 11, hour, tzinfo=UTC))


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("http://127.0.0.1:8123/login", "login"),
        ("http://127.0.0.1:9999/login?next=/cart#x", "login"),  # port, query, fragment ignored
        ("http://127.0.0.1:8123/", "root"),
        ("http://127.0.0.1:8123", "root"),
        ("http://127.0.0.1:8123/Cart/Items/", "cart__items"),
        ("http://127.0.0.1:8123/a b/../c", "a-b__-__c"),  # never a path component
    ],
)
def test_url_key(url: str, key: str) -> None:
    assert url_key(url) == key


def test_execution_ids_sort_by_time() -> None:
    assert _at(9, "zzz") < _at(10, "aaa")
    assert _at(9, "run1") == "20261211T090000Z-run1"


def test_render_is_the_exploration_snapshot_format() -> None:
    text = render(_page(OLD))
    assert text.startswith("### Page\n- Page URL: http://127.0.0.1:8123/login\n")
    assert f"```yaml\n{OLD}\n```" in text


def test_save_then_latest_reads_the_newest_other_execution(tmp_path: Path) -> None:
    assert save(tmp_path, _at(9, "old"), [_page(OLD), _page(OLD + " ", test="SC-2: u")]) == 2
    assert save(tmp_path, _at(10, "now"), [_page(NEW)]) == 1
    files = sorted(p.name for p in (tmp_path / "login" / _at(9, "old")).iterdir())
    assert files == ["sc-1-t-01.md", "sc-2-u-01.md"]
    # this run's own pages show the new UI: never the page before
    (before,) = {
        p.split("```yaml\n")[1].split("```")[0].strip()
        for p in latest(tmp_path, "/login", exclude_run="now")
    }
    assert before == OLD
    assert latest(tmp_path, "http://x/login", exclude_run="other") == (render(_page(NEW)),)
    assert latest(tmp_path, "http://x/cart", exclude_run="now") == ()


def test_unsafe_execution_ids_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        save(tmp_path, "../x", [_page(OLD)])


def test_oversized_pages_are_not_kept(tmp_path: Path) -> None:
    assert save(tmp_path, _at(9, "r"), [_page("x" * 300_000)]) == 0


def _state(entry: str) -> WorkflowState:
    return WorkflowState.model_validate(
        {"run_id": "now", "story_id": "K", "story": "s", "entry": entry}
    )


def test_old_pages_for_uses_the_store_only_for_execution_entry(
    sandbox_settings: Settings,
) -> None:
    store = sandbox_settings.snapshots_dir
    save(store, _at(9, "old"), [_page(OLD)])
    folder = sandbox_settings.sandbox_dir / "now"
    (folder / "snapshots").mkdir(parents=True)
    (folder / "snapshots" / "01.md").write_text("exploration", encoding="utf-8")
    failed = TestOutcome(
        test_id="SC-1", status="failed", duration_ms=1, failure_url="http://127.0.0.1:1/login"
    )
    assert old_pages_for(store, _state("execution"), failed, folder) == (render(_page(OLD)),)
    assert old_pages_for(store, _state("story"), failed, folder) == ("exploration",)
    # nothing stored for that URL (or no URL): the run's own snapshots
    elsewhere = failed.model_copy(update={"failure_url": "http://127.0.0.1:1/cart"})
    assert old_pages_for(store, _state("execution"), elsewhere, folder) == ("exploration",)
