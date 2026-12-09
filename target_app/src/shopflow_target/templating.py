"""Shared Jinja2 environment (own module, so routes and main don't import each other)."""

from pathlib import Path

from fastapi.templating import Jinja2Templates

TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")
