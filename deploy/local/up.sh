#!/bin/sh
# Build and start the whole stack on this machine. Safe to run again.
#   ./deploy/local/up.sh            DOCKER_CONTEXT picks the Docker to use
set -eu
cd "$(dirname "$0")/../.."
SECRETS=deploy/local/.secrets.env
if [ ! -f "$SECRETS" ]; then
  umask 077
  for name in POSTGRES_PASSWORD API_DB_PASSWORD WORKER_DB_PASSWORD OWNER_DB_PASSWORD \
              KEYCLOAK_PASSWORD LAUNCHER_TOKEN STATE_SECRET; do
    echo "$name=$(openssl rand -hex 24)"
  done > "$SECRETS"
  echo "KMS_KEY_MATERIAL=$(openssl rand -base64 32)" >> "$SECRETS"
fi
touch deploy/local/server.env    # your own choices (model, GitHub App): git-ignored
docker build --target server -t agentic-qa-server:local .
docker build --target runner -t agentic-qa-runner:local .
docker build -f web/Dockerfile -t agentic-qa-web:local .
docker compose --env-file "$SECRETS" --env-file deploy/local/server.env up -d --remove-orphans
echo "Web app: http://localhost:8080   Emails: http://localhost:8025"
