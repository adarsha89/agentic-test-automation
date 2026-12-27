"""The story a test belongs to, as a Playwright tag (2026-12-17, at the user's request).

Every generated spec and every test ported into the team's repository carries it, so one
story's tests run with `npx playwright test --grep @SHOP-11`. A story without a Jira key gets
its run's story id (`@run-1a2b3c4d`): every test is tagged the same way.
"""

import re

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def story_tag(story_id: str) -> str:
    """'SHOP-11' -> '@SHOP-11'. Only letters, digits, '_', '.', '-' (a tag has no spaces)."""
    return "@" + (_UNSAFE.sub("-", story_id).strip("-")[:60] or "story")


def has_tag(code: str, tag: str) -> bool:
    """Playwright's tag option names it: { tag: '@SHOP-11' } or { tag: ['@smoke', '@SHOP-11'] }."""
    quoted = rf"""['"`]{re.escape(tag)}['"`]"""
    return re.search(rf"\btag\s*:\s*(?:{quoted}|\[[^\]]*{quoted})", code) is not None


def tag_example(tag: str) -> str:
    return f"test('SC-1: …', {{ tag: '{tag}' }}, async ({{ page }}) => {{ … }})"
