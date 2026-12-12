#!/usr/bin/env bash
# Runs from any folder: cds to the project root (this script's parent) so uv finds the
# project's pyproject.toml / .venv. The browser is shown (APP_BROWSER_HEADED=true).
#
# Named variables, as arguments (name=value) or environment variables (NAME=value):
#   jira=SHOP-7             -> --jira SHOP-7
#   story="As a user ..."   -> --story "As a user ..."
#   story_file=path         -> --story-file <absolute path> (repeatable as an argument)
#   story_id=SHOP-7         -> --story-id SHOP-7 (needed with story / story_file, unless jira)
# Each option is added only when its variable is set and not empty. Any other argument is
# passed on to agentic-qa as it is.
#
#   scripts/create_or_modify_testcases_non_headless.sh jira=SHOP-7
#   scripts/create_or_modify_testcases_non_headless.sh story_id=SHOP-8 story_file=stories/shop-8.md
#   JIRA=SHOP-7 scripts/create_or_modify_testcases_non_headless.sh --reviewer qa
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

abs_path() {  # relative to where the script was CALLED from, resolved before the cd below
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "$PWD/$1" ;;
  esac
}

jira="${JIRA:-}"
story="${STORY:-}"
story_id="${STORY_ID:-}"
story_files=()
[[ -n "${STORY_FILE:-}" ]] && story_files+=("$(abs_path "$STORY_FILE")")
passthrough=()

for arg in "$@"; do
  case "$arg" in
    jira=*) jira="${arg#jira=}" ;;
    story=*) story="${arg#story=}" ;;
    story_id=*) story_id="${arg#story_id=}" ;;
    story_file=*) [[ -n "${arg#story_file=}" ]] && story_files+=("$(abs_path "${arg#story_file=}")") ;;
    *) passthrough+=("$arg") ;;
  esac
done

opts=()
[[ -n "$jira" ]] && opts+=(--jira "$jira")
[[ -n "$story" ]] && opts+=(--story "$story")
[[ -n "$story_id" ]] && opts+=(--story-id "$story_id")
for f in ${story_files[@]+"${story_files[@]}"}; do
  opts+=(--story-file "$f")
done

cd "$ROOT"
APP_BROWSER_HEADED=true exec uv run agentic-qa --automation-repo --file-defects --commit --debug \
  ${opts[@]+"${opts[@]}"} ${passthrough[@]+"${passthrough[@]}"}
