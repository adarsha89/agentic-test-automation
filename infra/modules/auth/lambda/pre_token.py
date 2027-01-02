"""Cognito calls this before it makes a token. Its access tokens lack what the API checks:
aud, email and email_verified (src/agentic_qa_server/api/auth.py)."""

from typing import Any


def handler(event: dict[str, Any], _context: object) -> dict[str, Any]:
    person = event["request"]["userAttributes"]
    claims: dict[str, Any] = {
        "aud": event["callerContext"]["clientId"],  # the only value Cognito accepts
        "email": person.get("email", ""),
        # an attribute is text, "true" or "false"; the API accepts only a real true
        "email_verified": person.get("email_verified") == "true",
    }
    if person.get("name"):
        claims["name"] = person["name"]
    event["response"] = {
        "claimsAndScopeOverrideDetails": {
            "accessTokenGeneration": {"claimsToAddOrOverride": claims}
        }
    }
    return event
