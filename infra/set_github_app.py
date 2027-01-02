#!/usr/bin/env python3
"""Connect the app on AWS to its GitHub App: python3 infra/set_github_app.py

Asks for the App's values and tests them with GitHub. Only if they work: the client secret and the
private key go to AWS Secrets Manager, the public values to infra/hourly/github.auto.tfvars. Secrets
are never printed and never on a command line. infra/up.sh then uses them."""

# ruff: noqa: S603, S607  (curl, openssl, aws and terraform from PATH; argument lists, no shell)

import getpass
import json
import subprocess
import sys
import time
from base64 import urlsafe_b64encode
from pathlib import Path

TFVARS = Path(__file__).parent / "hourly" / "github.auto.tfvars"
AWS = ["aws", "secretsmanager"]
NEEDED = {"contents": "write", "pull_requests": "write"}


def github(method: str, path: str, login: str, body: str = "") -> tuple[str, dict]:
    """The login goes to curl through stdin, where other programs can't see it."""
    command = ["curl", "-sS", "-m", "30", "-K", "-", "-X", method, "-w", "\n%{http_code}"]
    command += ["-H", "Accept: application/vnd.github+json", f"https://api.github.com{path}"]
    if body:
        command += ["-d", body]
    done = subprocess.run(command, input=login, capture_output=True, text=True)
    text, _, status = done.stdout.rpartition("\n")
    try:
        return status, json.loads(text)
    except ValueError:
        return status, {"message": done.stderr.strip() or "no readable answer"}


def b64(data: bytes) -> str:
    return urlsafe_b64encode(data).rstrip(b"=").decode()


def app_token(app_id: str, pem: Path) -> str:
    now = int(time.time())
    claims = {"iat": now - 60, "exp": now + 300, "iss": app_id}
    parts = [b64(json.dumps(p).encode()) for p in ({"alg": "RS256", "typ": "JWT"}, claims)]
    unsigned = ".".join(parts)
    signed = subprocess.run(
        ["openssl", "dgst", "-sha256", "-sign", str(pem)],
        input=unsigned.encode(),
        capture_output=True,
    )
    if signed.returncode:
        sys.exit("That file is not a usable private key. Nothing was saved.")
    return f"{unsigned}.{b64(signed.stdout)}"


def add_to_secret(name: str, values: dict[str, str]) -> None:
    secret = f"agentic-qa-staging/{name}"
    get = ["get-secret-value", "--secret-id", secret, "--query", "SecretString", "--output", "text"]
    old = subprocess.run(AWS + get, check=True, capture_output=True, text=True).stdout
    put = ["put-secret-value", "--secret-id", secret, "--secret-string", "file:///dev/stdin"]
    new = json.dumps(json.loads(old) | values)
    subprocess.run(AWS + put, check=True, input=new, text=True, stdout=subprocess.DEVNULL)


def main() -> None:
    app_id = input("App ID (a number): ").strip()
    client_id = input("Client ID: ").strip()
    pem = Path(input("Path of the private key (.pem): ").strip().strip("'\"")).expanduser()
    client_secret = getpass.getpass("Client secret (not shown): ").strip()
    if not app_id.isdigit() or not client_id.replace(".", "").isalnum():
        sys.exit("The App ID is a number, the Client ID letters and digits. Nothing was saved.")
    if not client_secret.isalnum():
        sys.exit("That is not a client secret. Nothing was saved.")
    if not pem.is_file():
        sys.exit(f"No file at {pem}. Nothing was saved.")

    status, app = github(
        "GET", "/app", f'header = "Authorization: Bearer {app_token(app_id, pem)}"\n'
    )
    if status != "200":
        sys.exit(
            f"GitHub refused the App ID or the key ({status}): {app.get('message')}\n"
            "Nothing was saved."
        )
    if app.get("client_id") != client_id:
        sys.exit("The Client ID belongs to another App. Nothing was saved.")
    missing = [p for p, level in NEEDED.items() if app.get("permissions", {}).get(p) != level]
    if missing:
        sys.exit(f"The App needs read and write for: {', '.join(missing)}. Nothing was saved.")
    # A made-up token: 404 or 422 means that GitHub accepted the client secret, 401 that it did not
    body = json.dumps({"access_token": "gho_" + "0" * 36})
    login = f'user = "{client_id}:{client_secret}"\n'
    status, answer = github("POST", f"/applications/{client_id}/token", login, body)
    if status not in ("404", "422"):
        sys.exit(
            f"GitHub refused the client secret ({status}): {answer.get('message')}\n"
            "Nothing was saved."
        )
    print(f"GitHub accepts the App {app['slug']!r}.")

    key = {"SERVER_GITHUB_PRIVATE_KEY": pem.read_text()}
    add_to_secret("api", key | {"SERVER_GITHUB_CLIENT_SECRET": client_secret})
    add_to_secret("worker", key)
    values = {"id": app_id, "slug": app["slug"], "client_id": client_id}
    lines = "".join(f"  {k} = {json.dumps(v)}\n" for k, v in values.items())
    TFVARS.write_text(f"github_app = {{\n{lines}}}\n")
    subprocess.run(["terraform", "fmt", str(TFVARS)], check=False, stdout=subprocess.DEVNULL)
    print("Saved. The app uses it after the next ./infra/up.sh")


if __name__ == "__main__":
    main()
