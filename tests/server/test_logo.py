"""The organisation's logo: who may set it, and what is accepted."""

import base64

import pytest
from pydantic import ValidationError

from agentic_qa_server.api.app import MAX_BODY
from agentic_qa_server.schemas import MAX_LOGO, Logo
from tests.server.conftest import Client, member

PNG = b"\x89PNG\r\n\x1a\n"


def data_url(image: bytes, kind: str = "image/png") -> str:
    return f"data:{kind};base64,{base64.b64encode(image).decode()}"


@pytest.mark.parametrize(
    ("image", "kind"),
    [
        (PNG + b"x", "image/png"),
        (b"\xff\xd8\xff\xe0", "image/jpeg"),
        (b"RIFF\n\x00\x00\x00WEBPVP8 ", "image/webp"),
        (PNG.ljust(MAX_LOGO, b"x"), "image/png"),
    ],
)
def test_images_are_accepted_and_fit_in_a_request(image: bytes, kind: str) -> None:
    accepted = Logo(logo=data_url(image, kind))
    assert accepted.logo == data_url(image, kind)
    assert len(accepted.model_dump_json()) < MAX_BODY


@pytest.mark.parametrize(
    ("value", "why"),
    [
        (data_url(b"<svg onload='x'/>", "image/svg+xml"), "use a PNG"),
        (data_url(b"<script>", "text/html"), "use a PNG"),
        ("https://example.test/logo.png", "use a PNG"),
        ("image/png;base64,iVBORw0KGgo=", "use a PNG"),
        ("", "use a PNG"),
        (data_url(b"<svg/>"), "not the kind of image"),
        (data_url(PNG) + '" onerror="x', "damaged"),
        (data_url(PNG.ljust(MAX_LOGO + 1, b"x")), "larger than 150 KB"),
    ],
)
def test_anything_else_is_refused(value: str, why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        Logo(logo=value)


async def test_an_admin_sets_it_and_everyone_in_the_organisation_sees_it(
    ann: Client, bob: Client
) -> None:
    at = f"/orgs/{ann.org}/logo"
    viewer, reviewer = await member(ann, "viewer"), await member(ann, "reviewer")
    assert await viewer.ok("GET", at) == {"logo": None}

    logo = {"logo": data_url(PNG)}
    assert (await reviewer.call("PUT", at, json=logo)).status_code == 403
    await ann.ok("PUT", at, json=logo)
    assert await viewer.ok("GET", at) == logo
    assert await bob.ok("GET", f"/orgs/{bob.org}/logo") == {"logo": None}
    exported = await ann.ok("GET", f"/orgs/{ann.org}/export")
    assert exported["orgs"][0]["logo"] == logo["logo"]

    refused = await ann.call("PUT", at, json={"logo": data_url(b"<svg/>")})
    assert refused.status_code == 422 and await viewer.ok("GET", at) == logo

    # the other organisation settings leave it alone
    settings = {"name": "Ann", "monthly_token_budget": 1, "max_active_runs": 1, "retention_days": 1}
    await ann.ok("PUT", f"/orgs/{ann.org}", json=settings)
    assert await viewer.ok("GET", at) == logo

    assert (await reviewer.call("DELETE", at)).status_code == 403
    await ann.ok("DELETE", at)
    assert await viewer.ok("GET", at) == {"logo": None}
    log = await ann.ok("GET", f"/orgs/{ann.org}/audit")
    assert {"org.logo_changed", "org.logo_removed"} <= {entry["action"] for entry in log}
