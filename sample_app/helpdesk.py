"""Helpdesk: the second sample application, to prove that nothing depends on ShopFlow.

    python sample_app/helpdesk.py            # http://127.0.0.1:8200

Different on purpose: two-step login (email, then password) at /signin, two kinds of users, its
data stays between runs, and no test ids. Standard library only. Test accounts, not secrets.
"""

import html
import os
import secrets
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

USERS = {
    "agent@helpdesk.test": (os.environ.get("HELPDESK_AGENT_PASSWORD", "agent-pass-1"), "Agent"),
    "lead@helpdesk.test": (os.environ.get("HELPDESK_LEAD_PASSWORD", "lead-pass-1"), "Team lead"),
}
PROOF = os.environ.get("HELPDESK_PROOF", "")  # the ownership file a workspace asks for
sessions: dict[str, str] = {}
tickets: list[dict[str, str]] = [
    {"title": "Printer on floor 2 is offline", "status": "Open"},
    {"title": "Reset VPN access", "status": "Open"},
]

STYLE = "body{font:16px system-ui;max-width:40rem;margin:2rem auto}label{display:block}"


def page(title: str, body: str) -> str:
    return (
        f"<!doctype html><html lang='en'><head><title>{title} · Helpdesk</title>"
        f"<style>{STYLE}</style></head><body><h1>{title}</h1>{body}</body></html>"
    )


class Helpdesk(BaseHTTPRequestHandler):
    server_version = "Helpdesk"

    def send(self, body: str, status: int = 200, kind: str = "text/html") -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def go(self, path: str, cookie: str = "") -> None:
        self.send_response(303)
        self.send_header("Location", path)
        if cookie:
            self.send_header("Set-Cookie", f"{cookie}; Path=/; HttpOnly; SameSite=Lax")
        self.send_header("Content-Length", "0")
        self.end_headers()

    @property
    def user(self) -> str | None:
        found = SimpleCookie(self.headers.get("Cookie", "")).get("session")
        return sessions.get(found.value) if found else None

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            self.send("ok", kind="text/plain")
        elif path == "/.well-known/agentic-qa.txt" and PROOF:
            self.send(PROOF, kind="text/plain")
        elif path in ("/", "/signin"):
            self.go("/tickets") if self.user else self.send(self.email_step())
        elif path == "/tickets":
            self.send(self.ticket_page()) if self.user else self.go("/signin")
        else:
            self.send(page("Page not found", "<a href='/tickets'>Back to tickets</a>"), 404)

    def do_POST(self) -> None:
        length = min(int(self.headers.get("Content-Length", "0")), 10_000)
        form = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode()).items()}
        path, email = urlsplit(self.path).path, form.get("email", "").strip().lower()
        if path == "/signin":
            if email not in USERS:
                self.send(self.email_step("We don't know this email address."), 422)
            else:
                self.send(self.password_step(email))
        elif path == "/signin/password":
            known = USERS.get(email)
            if known is None or not secrets.compare_digest(known[0], form.get("password", "")):
                self.send(self.password_step(email, "That password is not right."), 401)
            else:
                token = secrets.token_hex(16)
                sessions[token] = email
                self.go("/tickets", f"session={token}")
        elif path == "/signout":
            self.go("/signin", "session=")
        elif path == "/tickets" and self.user:
            title = form.get("title", "").strip()
            if not title:
                self.send(self.ticket_page("Give the ticket a title."), 422)
            else:
                tickets.append({"title": title[:100], "status": "Open"})
                self.go("/tickets")
        else:
            self.go("/signin")

    @staticmethod
    def alert(text: str) -> str:
        return f"<p role='alert'>{html.escape(text)}</p>" if text else ""

    def email_step(self, problem: str = "") -> str:
        return page(
            "Sign in",
            f"{self.alert(problem)}<form method='post' action='/signin'><label>Work email "
            "<input name='email' type='email' required></label><button>Continue</button></form>",
        )

    def password_step(self, email: str, problem: str = "") -> str:
        safe = html.escape(email, quote=True)
        return page(
            "Enter your password",
            f"{self.alert(problem)}<form method='post' action='/signin/password'>"
            f"<p>Signing in as {safe}</p><input type='hidden' name='email' value='{safe}'>"
            "<label>Password <input name='password' type='password' required></label>"
            "<button>Sign in</button></form>",
        )

    def ticket_page(self, problem: str = "") -> str:
        email = self.user or ""
        rows = "".join(
            f"<tr><td>{html.escape(t['title'])}</td><td>{t['status']}</td></tr>" for t in tickets
        )
        return page(
            "Tickets",
            f"<p>Signed in as {USERS[email][1]}</p>"
            "<form method='post' action='/signout'><button>Sign out</button></form>"
            f"<table><thead><tr><th>Title</th><th>Status</th></tr></thead><tbody>{rows}</tbody>"
            f"</table><h2>New ticket</h2>{self.alert(problem)}"
            "<form method='post' action='/tickets'>"
            "<label>Ticket title <input name='title'></label>"
            "<button>Create ticket</button></form>",
        )

    def log_message(self, format: str, *args: object) -> None:
        pass


if __name__ == "__main__":
    host, port = os.environ.get("HELPDESK_HOST", "127.0.0.1"), int(os.environ.get("PORT", "8200"))
    ThreadingHTTPServer((host, port), Helpdesk).serve_forever()
