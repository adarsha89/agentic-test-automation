#!/usr/bin/env bash

## Build one HTML report from DeepEval test run JSONs (eval-results/test_run_*.json).
## Usage:
##   scripts/generate_aggregate_eval_html_report.sh                          # every eval-results/test_run_*.json
##   scripts/generate_aggregate_eval_html_report.sh --latest 3               # only the 3 newest runs
##   scripts/generate_aggregate_eval_html_report.sh <dir|run.json>... [-o <out.html>]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"    # scripts/ → project root
cd -- "$PROJECT_DIR"                                   # so every path below is relative to the project

RESULTS_DIR="$PROJECT_DIR/eval-results"

# With no file/dir arguments, the generator reads every test_run_*.json in eval-results/. Fail early with a clear message.
has_inputs=false
skip_next=false
for arg in "$@"; do
    if $skip_next; then skip_next=false; continue; fi
    case "$arg" in
        -o|--output|--latest) skip_next=true ;;
        -*) ;;
        *) has_inputs=true ;;
    esac
done
if ! $has_inputs && ! compgen -G "$RESULTS_DIR/test_run_*.json" > /dev/null; then
    echo "No test run JSON found (looked for $RESULTS_DIR/test_run_*.json). Run an eval first." >&2
    exit 1
fi

# Output defaults to eval-results/html/deepeval_report.html (set by the generator; override with -o).
# Use the project's interpreter via uv (macOS has no bare `python` on PATH by default)
uv run python -m utils.generate_report "$@"
