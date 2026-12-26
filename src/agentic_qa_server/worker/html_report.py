"""Playwright's own HTML report of the last run, fit to leave this app in the tests ZIP.

The report as Playwright writes it has every typed value in its step list ('Fill "<password>"'),
in page text and in the traces. So: every secret is replaced, traces are left out (the run page
has them), and only the files the report refers to go in. A report that can't be read this way is
not offered at all.

The data is one ZIP of JSON files, as base64 in a <template> of index.html (Playwright 1.65)."""

import base64
import binascii
import html
import io
import json
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from agentic_qa.engine.config import E2E_DEMO_PASSWORD, EngineConfig

HIDDEN = "[hidden]"
MAX_REPORT_BYTES = 50_000_000
TEXT = (".md", ".txt", ".json")
SHOWN = (".png", ".jpg", ".jpeg", *TEXT)
_DATA = re.compile(
    r'(<template id="playwrightReportBase64">data:application/zip;base64,)([A-Za-z0-9+/=]+)'
)


def secrets_of(config: EngineConfig) -> tuple[str, ...]:
    """What must not leave: passwords and tokens, and the user names of the customer's own app
    (the demo shop's are public). The longest first: one may be part of another."""
    found = {E2E_DEMO_PASSWORD, *config.secret_values()}
    if config.target_kind == "external":
        found |= {u.username for u in config.target_users}
    spelled = {v for s in found if s for v in (s, quote(s, safe=""), html.escape(s))}
    return tuple(sorted(spelled, key=len, reverse=True))


def _hide(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, HIDDEN)
    return text


def _clean(value: Any, secrets: tuple[str, ...], used: set[str]) -> Any:
    """The same JSON without secrets and without attachments that are left out."""
    if isinstance(value, str):
        return _hide(value, secrets)
    if isinstance(value, list):
        return [_clean(v, secrets, used) for v in value if not _left_out(v)]
    if isinstance(value, dict):
        path = value.get("path")
        if isinstance(path, str) and path.startswith("data/"):
            used.add(path)
        return {k: _clean(v, secrets, used) for k, v in value.items()}
    return value


def _left_out(value: Any) -> bool:
    path = value.get("path") if isinstance(value, dict) else None
    return isinstance(path, str) and path.startswith("data/") and not path.endswith(SHOWN)


def shareable_report(folder: Path, secrets: tuple[str, ...]) -> dict[str, bytes]:
    """Name inside the report -> content. {} = there is no report, or it can't be cleaned."""
    try:
        page = (folder / "index.html").read_text("utf-8")
        found = _DATA.findall(page)
        if len(found) != 1:
            return {}
        used: set[str] = set()
        cleaned = io.BytesIO()
        with (
            zipfile.ZipFile(io.BytesIO(base64.b64decode(found[0][1], validate=True))) as old,
            zipfile.ZipFile(cleaned, "w", zipfile.ZIP_DEFLATED) as new,
        ):
            if sum(i.file_size for i in old.infolist()) > MAX_REPORT_BYTES:
                return {}
            for name in old.namelist():
                data = _clean(json.loads(old.read(name)), secrets, used)
                new.writestr(name, json.dumps(data))
        encoded = base64.b64encode(cleaned.getvalue()).decode()
        files = {"index.html": _DATA.sub(lambda m: m[1] + encoded, page).encode()}
        inside = (folder / "data").resolve()
        for name in sorted(used):
            path = (folder / name).resolve()
            if not path.is_relative_to(inside) or not path.is_file():
                continue  # the names come from a runner: nothing outside the report
            content = path.read_bytes()
            if name.endswith(TEXT):
                content = _hide(content.decode("utf-8"), secrets).encode()
            files[name] = content
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, binascii.Error):
        return {}
    return files if sum(map(len, files.values())) <= MAX_REPORT_BYTES else {}
