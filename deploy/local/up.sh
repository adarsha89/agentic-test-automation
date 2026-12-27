#!/bin/sh
# Build and start the whole stack on this machine. Safe to run again.
#   ./deploy/local/up.sh            DOCKER_CONTEXT picks the Docker to use
# Langfuse on this machine (LANGFUSE_DIR, default ~/langfuse) runs only while
# SERVER_TRACING_ENABLED is true: started here when it is on, stopped (data kept) when it is off.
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

stack() {
  docker compose --env-file "$SECRETS" --env-file deploy/local/server.env "$@"
}

# The values the worker will get: Compose reads server.env, and the shell wins over it
SETTINGS=$(stack config --environment)
setting() {
  printf '%s\n' "$SETTINGS" | sed -n "s/^$1=//p"
}

langfuse() {
  dir=${LANGFUSE_DIR:-$HOME/langfuse}
  case "$(setting SERVER_TRACING_ENABLED | tr '[:upper:]' '[:lower:]')" in
    true|1|yes|on|t|y) ;;
    *)
      # its containers restart with Docker, so "not started" is not enough
      if [ -n "$(docker ps -q --filter label=com.docker.compose.project=langfuse)" ]; then
        echo "Tracing is off: stopping Langfuse (its data is kept)"
        docker compose -p langfuse stop || echo "WARNING: could not stop Langfuse" >&2
      fi
      return 0 ;;
  esac
  case "$(setting SERVER_LANGFUSE_BASE_URL)" in
    ""|*://host.docker.internal*) ;;
    *) echo "Tracing is on, to a Langfuse elsewhere: none started here"; return 0 ;;
  esac
  if [ ! -f "$dir/docker-compose.yml" ]; then
    echo "WARNING: tracing is on, but there is no Langfuse in $dir (set LANGFUSE_DIR)" >&2
    return 0
  fi
  echo "Tracing is on: starting Langfuse, http://localhost:3000"
  (cd "$dir" && docker compose -p langfuse up -d) ||
    echo "WARNING: Langfuse did not start; runs will not be traced" >&2
}

langfuse
docker build --target server -t agentic-qa-server:local .
docker build --target runner -t agentic-qa-runner:local .
docker build -f web/Dockerfile -t agentic-qa-web:local .
stack up -d --remove-orphans
echo "Web app: http://localhost:8080   Emails: http://localhost:8025"
