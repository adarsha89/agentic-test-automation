#!/bin/sh
# Enable or disable accounts of the running stack. New accounts start disabled.
#   ./deploy/local/accounts.sh list | enable EMAIL... | disable EMAIL...
set -eu
cd "$(dirname "$0")/../.."
exec docker compose --env-file deploy/local/.secrets.env --env-file deploy/local/server.env \
  run --rm --no-deps -T migrate python -m agentic_qa_server.accounts "$@"
