"""python -m agentic_qa_server.db.migrate: bring the database up to date."""

from pathlib import Path

from alembic import command
from alembic.config import Config


def main() -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent))
    config.set_main_option("path_separator", "os")
    command.upgrade(config, "head")
    print("database is up to date")


if __name__ == "__main__":
    main()
