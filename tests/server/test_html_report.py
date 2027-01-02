"""The run's HTML report in the tests ZIP: screenshots of failures in, secrets out."""

import base64
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from agentic_qa.config import Settings
from agentic_qa.engine.config import TargetUser
from agentic_qa_server.worker.html_report import secrets_of, shareable_report
from tests.fakes import shop_users

SECRET = 'p@ss"w\\rd é'
HEAD = '<html><template id="playwrightReportBase64">data:application/zip;base64,'


def _write(folder: Path, data: dict[str, Any]) -> Path:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as inner:
        inner.writestr("report.json", json.dumps({"files": []}))
        inner.writestr("a.json", json.dumps(data))
    (folder / "data").mkdir(parents=True)
    (folder / "index.html").write_text(
        HEAD + base64.b64encode(out.getvalue()).decode() + "</template></html>"
    )
    (folder / "data/shot.png").write_bytes(b"\x89PNG \xff")
    (folder / "data/page.md").write_text(f"- textbox: {SECRET}")
    (folder / "data/trace.zip").write_bytes(b"trace")
    (folder / "data/earlier-run.png").write_bytes(b"old")
    return folder


def _inner(files: dict[str, bytes]) -> Any:
    encoded = files["index.html"].decode().removeprefix(HEAD).split("<")[0]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as inner:
        return json.loads(inner.read("a.json"))


ATTACHED = [
    {"name": "screenshot", "path": "data/shot.png"},
    {"name": "error-context", "path": "data/page.md"},
    {"name": "trace", "path": "data/trace.zip"},
]


def test_screenshots_stay_and_secrets_and_traces_go(tmp_path: Path) -> None:
    config = Settings(target_throwaway=True, target_users=shop_users(SECRET))
    step = {"title": f'Fill "{SECRET}"', "url": "/x?p=p%40ss%22w%5Crd%20%C3%A9"}
    report = _write(tmp_path / "r", {"steps": [step], "attachments": ATTACHED})
    files = shareable_report(report, secrets_of(config))
    assert set(files) == {"index.html", "data/shot.png", "data/page.md"}
    assert files["data/shot.png"] == b"\x89PNG \xff"
    assert files["data/page.md"] == b"- textbox: [hidden]"
    data = _inner(files)
    assert data["steps"] == [{"title": 'Fill "[hidden]"', "url": "/x?p=[hidden]"}]
    assert [a["name"] for a in data["attachments"]] == ["screenshot", "error-context"]


def test_the_users_of_a_customers_app_are_hidden_too() -> None:
    user = TargetUser(name="admin", username="ann@corp.example", password=SecretStr("pw-123"))
    config = Settings(target_base_url="https://app.example.com", target_users=(user,))
    assert {"ann@corp.example", "pw-123"} <= set(secrets_of(config))


def test_a_file_outside_the_report_is_never_read(tmp_path: Path) -> None:
    (tmp_path / "outside.png").write_bytes(b"private")
    link = {"name": "x", "path": "data/../../outside.png"}
    report = _write(tmp_path / "r", {"attachments": [link]})
    assert set(shareable_report(report, ())) == {"index.html"}


@pytest.mark.parametrize("page", [None, "<html>another format</html>", HEAD + "bm90IGEgemlw<"])
def test_a_report_that_cannot_be_cleaned_is_not_offered(tmp_path: Path, page: str | None) -> None:
    if page is not None:
        (tmp_path / "index.html").write_text(page)
    assert shareable_report(tmp_path, ("x",)) == {}
