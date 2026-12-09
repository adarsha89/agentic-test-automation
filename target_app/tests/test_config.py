import pytest
from pydantic import ValidationError

from shopflow_target.config import Settings


def test_defaults_are_clean() -> None:
    settings = Settings(_env_file=None)
    assert settings.bugs == frozenset()
    assert settings.ui_variant == "v1"


def test_bugs_are_read_as_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPFLOW_BUGS", " tax_rounding , ")
    assert Settings(_env_file=None).bugs == frozenset({"tax_rounding"})


def test_unknown_bug_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPFLOW_BUGS", "tax_rounding,typo")
    with pytest.raises(ValidationError, match="unknown SHOPFLOW_BUGS"):
        Settings(_env_file=None)


def test_unknown_ui_variant_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPFLOW_UI_VARIANT", "v3")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_session_secret_is_random_per_instance() -> None:
    first = Settings(_env_file=None).session_secret.get_secret_value()
    second = Settings(_env_file=None).session_secret.get_secret_value()
    assert first != second


def test_empty_values_mean_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPFLOW_BUGS", "")
    monkeypatch.setenv("SHOPFLOW_UI_VARIANT", "")
    settings = Settings(_env_file=None)
    assert (settings.bugs, settings.ui_variant) == (frozenset(), "v1")
