"""Clone (pinned) and index the automation repo: `uv run python -m agentic_qa.automation_repo`.

The same preparation the CLI does with --automation-repo, on its own: useful to check the
repo, the index and the profile before a run, and in CI.
"""

import argparse
import sys

from agentic_qa.automation_repo import RepoError, prepare
from agentic_qa.config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sync"], nargs="?", default="sync")
    parser.parse_args(argv)
    settings = get_settings()
    try:
        prepared = prepare(settings)
    except RepoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    p = prepared.profile
    print(f"repo: {p.url} @ {p.commit[:12]} -> {prepared.root}")
    print(f"index: {settings.automation_index_dir} ({settings.automation_repo_collection})")
    print(f"files: {len(p.files)}  {prepared.summary}")
    print(
        f"kind: {p.kind}  page_objects={len(p.pages)} fixture_files={len(p.fixtures)} "
        f"spec_files={len(p.specs)} framework_files={len(p.framework_files)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
