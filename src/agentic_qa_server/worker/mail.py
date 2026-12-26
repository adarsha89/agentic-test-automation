"""One short email when a run waits for a person. No story text, code or page content."""

import logging
import smtplib
from email.message import EmailMessage

from agentic_qa_server.db.models import Run
from agentic_qa_server.settings import ServerSettings

log = logging.getLogger("worker")


def tell_reviewers(settings: ServerSettings, people: list[str], run: Run) -> None:
    if not settings.smtp_host or not people:
        return
    message = EmailMessage()
    message["From"] = settings.mail_from
    message["To"] = settings.mail_from
    message["Subject"] = "A test run is waiting for your review"
    link = f"{settings.web_origin}/orgs/{run.org_id}/runs/{run.id}"
    message.set_content(f"A run needs a decision before it can go on:\n\n{link}\n")
    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as smtp:
            smtp.send_message(message, to_addrs=people)  # addresses stay out of the headers
    except OSError as exc:  # the notice in the app is still there
        log.warning("mail not sent: %s", type(exc).__name__)
