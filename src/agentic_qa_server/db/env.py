"""Alembic: runs as the tables' owner (SERVER_DATABASE_URL of the `migrate` service)."""

from alembic import context
from sqlalchemy import create_engine

from agentic_qa_server.settings import get_settings

with (
    create_engine(get_settings().database_url.get_secret_value()).connect() as connection,
):
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()
