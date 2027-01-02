"""The access token: what Cognito's Lambda adds, and what the API accepts. Real signatures."""

import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from starlette.requests import Request

from agentic_qa_server.api.auth import claims
from agentic_qa_server.settings import ServerSettings

ISSUER = "https://cognito-idp.test/pool"
CLIENT = "client-1"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
LAMBDA = Path(__file__).parents[2] / "infra/modules/auth/lambda/pre_token.py"


def added_by_lambda(attributes: dict[str, str]) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("pre_token", LAMBDA)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    event = {
        "callerContext": {"clientId": CLIENT},
        "request": {"userAttributes": attributes},
        "response": {},
    }
    details = module.handler(event, None)["response"]["claimsAndScopeOverrideDetails"]
    assert list(details) == ["accessTokenGeneration"]  # the ID token stays as it is
    found: dict[str, Any] = details["accessTokenGeneration"]["claimsToAddOrOverride"]
    return found


async def ask(settings: ServerSettings, **token: Any) -> dict[str, Any]:
    now = int(time.time())
    body = {"iss": ISSUER, "sub": "s-1", "iat": now, "exp": now + 300, **token}
    signed = jwt.encode(body, KEY, algorithm="RS256")
    jwks = SimpleNamespace(get_signing_key_from_jwt=lambda _: SimpleNamespace(key=KEY.public_key()))
    own = settings.model_copy(update={"oidc_issuer": ISSUER, "oidc_audience": CLIENT})
    headers = [(b"authorization", f"Bearer {signed}".encode())]
    services: Any = SimpleNamespace(settings=own, jwks=jwks)
    return await claims(Request({"type": "http", "headers": headers}), services)


async def test_the_api_accepts_a_cognito_access_token(settings: ServerSettings) -> None:
    added = added_by_lambda({"email": "ann@example.test", "email_verified": "true", "name": "Ann"})
    found = await ask(settings, token_use="access", client_id=CLIENT, **added)
    assert (found["email"], found["email_verified"], found["name"]) == (
        "ann@example.test",
        True,
        "Ann",
    )


@pytest.mark.parametrize("value", ["false", "", None])
def test_an_unconfirmed_address_is_not_true(value: str | None) -> None:
    attributes = {"email": "ann@example.test"} | (
        {} if value is None else {"email_verified": value}
    )
    assert added_by_lambda(attributes)["email_verified"] is False


@pytest.mark.parametrize(
    "token",
    [
        {"token_use": "id", "aud": CLIENT},  # right audience, wrong kind
        {"token_use": "access"},  # the Lambda did not run
        {"token_use": "access", "aud": "another-client"},
    ],
)
async def test_other_tokens_are_refused(settings: ServerSettings, token: dict[str, str]) -> None:
    with pytest.raises(HTTPException) as refused:
        await ask(settings, **token)
    assert refused.value.status_code == 401


async def test_keycloak_tokens_have_no_token_use(settings: ServerSettings) -> None:
    assert (await ask(settings, aud=CLIENT))["sub"] == "s-1"
