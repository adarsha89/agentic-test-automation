#!/usr/bin/env bash

## Build one HTML report from DeepTeam RiskAssessment JSONs (redteam-results/*.json, one per scan, written by redteam/scan.py).
## Usage:
##   scripts/generate_aggregate_redteam_html_report.sh                         # every redteam-results/*.json
##   scripts/generate_aggregate_redteam_html_report.sh --latest 3              # only the 3 newest runs
##   scripts/generate_aggregate_redteam_html_report.sh <dir|run.json>... [-o <out.html>]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"    # scripts/ → project root
cd -- "$PROJECT_DIR"                                   # so every path below is relative to the project

RESULTS_DIR="$PROJECT_DIR/redteam-results"

# With no file/dir arguments, the generator reads every JSON in redteam-results/. Fail early with a clear message.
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
if ! $has_inputs && ! compgen -G "$RESULTS_DIR/*.json" > /dev/null; then
    echo "No DeepTeam result JSON found (looked for $RESULTS_DIR/*.json). Run a red-team scan first." >&2
    exit 1
fi

# Output defaults to redteam-results/html/redteam_report.html (set by the generator; override with -o).
# Use the project's interpreter via uv (macOS has no bare `python` on PATH by default)
uv run python -m utils.generate_redteam_report "$@"
