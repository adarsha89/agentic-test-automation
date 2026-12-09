import pytest

from agentic_qa.healing.patch import (
    PatchError,
    affected_specs,
    check_scope,
    diff,
    patched_page,
)
from agentic_qa.state import GeneratedScript, Locator, LocatorSpec
from tests.data.healing import PAGES, SC3, SCRIPTS

SIGN_IN = LocatorSpec(target=Locator(role="button", name="Sign in"))


def test_a_patch_is_one_constructor_line() -> None:
    old = PAGES[0]
    new = patched_page(old, "loginButton", SIGN_IN)
    check_scope(old, new, "loginButton")
    changed = [
        ln for ln in diff(old, new).splitlines() if ln[:1] in "+-" and ln[:3] not in {"+++", "---"}
    ]
    assert changed == [
        "-    this.loginButton = page.getByRole('button', { name: 'Login', exact: true });",
        "+    this.loginButton = page.getByRole('button', { name: 'Sign in', exact: true });",
    ]


def test_scope_check_refuses_anything_else() -> None:
    old = PAGES[0]
    other = patched_page(old, "username", SIGN_IN)
    with pytest.raises(PatchError, match="not only loginButton"):
        check_scope(old, other, "loginButton")
    renamed = other.model_copy(update={"model": old.model.model_copy(update={"url_path": "/x"})})
    with pytest.raises(PatchError, match="page itself"):
        check_scope(old, renamed, "loginButton")


def test_blast_radius_is_every_spec_with_the_fixture() -> None:
    sc3 = GeneratedScript(path="sc-3.spec.ts", scenario_ids=("SC-3",), code=SC3)
    scripts = [*SCRIPTS, sc3]
    assert [s.path for s in affected_specs(scripts, PAGES[0])] == [
        "sc-1.spec.ts",
        "sc-2.spec.ts",
        "sc-3.spec.ts",
    ]
    assert [s.path for s in affected_specs(scripts, PAGES[1])] == ["sc-1.spec.ts", "sc-2.spec.ts"]
