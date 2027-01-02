"""Which accounts may use the app. Run by an operator, as the database owner:

    ./deploy/local/accounts.sh list
    ./deploy/local/accounts.sh enable ann@example.com bob@example.com
    ./deploy/local/accounts.sh disable ann@example.com
    ./deploy/local/accounts.sh super-admin ann@example.com       (enables the account too)
    ./deploy/local/accounts.sh not-super-admin ann@example.com

A super admin enables and disables accounts in the web app; only this command makes one.

An account is known here after its first sign-in with a confirmed email address."""

import argparse
import sys
from collections.abc import Sequence

from sqlalchemy import Engine, create_engine, func, select, update

from agentic_qa_server.db.models import User
from agentic_qa_server.settings import get_settings


def change(engine: Engine, emails: Sequence[str], **values: bool) -> list[str]:
    """All of them or none. Returns the addresses without an account."""
    wanted = {e.strip().lower() for e in emails}
    with engine.begin() as connection:
        match = func.lower(User.email).in_(wanted)
        known = set(connection.scalars(select(func.lower(User.email)).where(match)))
        if missing := sorted(wanted - known):
            return missing
        connection.execute(update(User).where(match).values(**values))
    return []


CHANGES = {
    "enable": {"enabled": True},
    "disable": {"enabled": False},
    "super-admin": {"super_admin": True, "enabled": True},
    "not-super-admin": {"super_admin": False},
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="accounts")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every account, disabled ones first")
    for name in CHANGES:
        commands.add_parser(name).add_argument("emails", nargs="+", metavar="EMAIL")
    args = parser.parse_args(argv)

    engine = create_engine(get_settings().database_url.get_secret_value())
    try:
        if args.command == "list":
            with engine.connect() as connection:
                query = select(User.enabled, User.super_admin, User.email, User.created_at)
                for row in connection.execute(query.order_by(User.enabled, User.created_at)):
                    state = "enabled " if row.enabled else "disabled"
                    role = "  super admin" if row.super_admin else ""
                    print(f"{state}  {row.created_at:%Y-%m-%d}  {row.email}{role}")
            return 0
        missing = change(engine, args.emails, **CHANGES[args.command])
    finally:
        engine.dispose()
    if missing:
        print(
            f"No account: {', '.join(missing)}. Nothing was changed. The person must first "
            "create the account, confirm the email address and sign in once.",
            file=sys.stderr,
        )
        return 1
    print(f"{args.command}: done for {', '.join(args.emails)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
