#!/usr/bin/env bash
# Local deployment of the Agentic QA workflow (written by the coach: Review again).
#
# The app runs where it is checked out: config.py resolves sandbox/, target_app/ and .env
# from the project folder, and requirements.md keeps cloud deployment out of scope.
#
#   scripts/deploy_local.sh setup     # tools, deps, browser, .env (idempotent)
#   scripts/deploy_local.sh start     # ShopFlow in the background on 127.0.0.1:8000
#   scripts/deploy_local.sh check     # preflight: tools, Ollama models, ShopFlow, .env
#   scripts/deploy_local.sh run ARGS  # uv run agentic-qa ARGS (after a preflight)
#   scripts/deploy_local.sh status | stop | reset-db
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT/sandbox/run"            # pid + log (sandbox/** is gitignored)
PID_FILE="$RUN_DIR/shopflow.pid"
LOG_FILE="$RUN_DIR/shopflow.log"
DB_FILE="$ROOT/target_app/.data/shopflow.db"   # = APP_TARGET_DB_PATH in .env (--db-facts)
ENV_FILE="$ROOT/.env"
PORT=8000
HEALTH="http://127.0.0.1:$PORT/health"
MODELS=("qwen2.5:14b-instruct" "mistral-small:22b")   # agents, DeepEval judge

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

env_value() {  # KEY's value: .env.local wins over .env, as in config.py ("" if absent)
  local f v
  for f in "$ROOT/.env.local" "$ENV_FILE"; do
    [[ -f "$f" ]] || continue
    v="$(grep -E "^$1=" "$f" | tail -n 1 | cut -d= -f2- || true)"
    [[ -n "$v" ]] && { echo "$v"; return; }
  done
  echo ""
}

users_password() {  # the one password of all test users, "" if there are none
  env_value APP_TARGET_USERS | python3 -c '
import json, sys
print(next((u["password"] for u in json.loads(sys.stdin.read().strip() or "[]")), ""))'
}

need_tools() {
  local t
  for t in uv node npx uvx curl; do
    command -v "$t" >/dev/null || die "$t is not installed"
  done
}

ensure_env() {
  if [[ ! -f "$ENV_FILE" ]]; then
    cp "$ROOT/.env.example" "$ENV_FILE"
    chmod 600 "$ENV_FILE"
    say "created .env from .env.example (mode 600)"
  fi
  if [[ -z "$(env_value APP_TARGET_USERS)" ]]; then
    # ShopFlow as the target, with a throwaway password (test data, never a real account).
    python3 - "$ENV_FILE" "$ROOT/target_app/target.json" "$DB_FILE" <<'PY'
import json, pathlib, re, secrets, sys
env, target, db = (pathlib.Path(a) for a in sys.argv[1:])
values, password = json.loads(target.read_text()), secrets.token_urlsafe(18)
for user in values["target_users"]:
    user["password"] = password
lines = {("APP_" + k).upper(): v for k, v in values.items()} | {"APP_TARGET_DB_PATH": str(db)}
text = env.read_text()
for key, value in lines.items():
    shown = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
    text = re.sub(rf"(?m)^{key}=.*\n?", "", text).rstrip("\n") + f"\n{key}={shown}\n"
env.write_text(text)
PY
    say "set ShopFlow as the target in .env (random password; ShopFlow is seeded with it)"
    if [[ -f "$DB_FILE" ]]; then
      say "note: $DB_FILE was seeded with an older password: run reset-db"
    fi
  fi
}

running() { [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }
healthy() { curl -fsS -m 3 "$HEALTH" >/dev/null 2>&1; }

cmd_setup() {
  need_tools
  say "== Python deps (agent system, all groups)"
  (cd "$ROOT" && uv sync --locked --all-groups)
  say "== Python deps (ShopFlow target)"
  (cd "$ROOT/target_app" && uv sync --locked)
  say "== Node deps + Chromium"
  (cd "$ROOT" && npm ci --no-audit --no-fund && npx playwright install chromium)
  say "== MCP servers (pre-fetch so the first run does not wait)"
  uvx --from "mcp-server-git==2026.12.5" mcp-server-git --help >/dev/null 2>&1 \
    || say "warn: could not pre-fetch mcp-server-git (only --commit needs it)"
  ensure_env
  say "setup done. Next: scripts/deploy_local.sh start"
}

cmd_start() {
  ensure_env
  if healthy; then
    running && { say "ShopFlow already running (pid $(cat "$PID_FILE"))"; return; }
    die "something else answers on $HEALTH: stop it first"
  fi
  mkdir -p "$RUN_DIR"
  local pw
  pw="$(users_password)"
  # Same DB file the DB MCP server reads (--db-facts); switches come from .env if set there.
  (cd "$ROOT/target_app" && \
    SHOPFLOW_DB_PATH="$DB_FILE" SHOPFLOW_DEMO_PASSWORD="$pw" \
    nohup uv run --locked uvicorn shopflow_target.main:create_app \
      --factory --host 127.0.0.1 --port "$PORT" >"$LOG_FILE" 2>&1 &
    echo $! >"$PID_FILE")
  local _
  for _ in $(seq 1 30); do
    if healthy; then
      say "ShopFlow up at http://127.0.0.1:$PORT (pid $(cat "$PID_FILE"), log $LOG_FILE)"
      return
    fi
    sleep 1
  done
  tail -n 30 "$LOG_FILE" >&2
  die "ShopFlow did not become healthy in 30 s"
}

cmd_stop() {
  if running; then
    local pid
    pid="$(cat "$PID_FILE")"
    pkill -P "$pid" 2>/dev/null || true   # uv's child (uvicorn)
    kill "$pid" 2>/dev/null || true
    local _
    for _ in $(seq 1 20); do   # uvicorn shuts down gracefully: wait until it stops answering
      healthy || break
      sleep 0.5
    done
    healthy && die "ShopFlow (pid $pid) still answers after 10 s"
    say "ShopFlow stopped (pid $pid)"
  else
    say "ShopFlow is not running (no live pid file)"
  fi
  rm -f "$PID_FILE"
}

cmd_status() {
  if healthy; then say "ShopFlow: healthy at $HEALTH"; else say "ShopFlow: down"; fi
  running && say "pid: $(cat "$PID_FILE")" || true
}

cmd_check() {
  local ok=1 m tags
  need_tools
  [[ -n "$(users_password)" ]] || { say "FAIL .env: APP_TARGET_USERS empty"; ok=0; }
  tags="$(curl -fsS -m 3 http://127.0.0.1:11434/api/tags 2>/dev/null || true)"
  if [[ -z "$tags" ]]; then
    say "FAIL Ollama is not running (ollama serve)"; ok=0
  else
    for m in "${MODELS[@]}"; do
      if grep -q "\"$m\"" <<<"$tags"; then say "ok   model $m"; else say "FAIL model $m: ollama pull $m"; ok=0; fi
    done
  fi
  if healthy; then say "ok   ShopFlow $HEALTH"; else say "FAIL ShopFlow down: scripts/deploy_local.sh start"; ok=0; fi
  [[ -d "$ROOT/node_modules/@playwright" ]] && say "ok   node_modules" || { say "FAIL node_modules: setup"; ok=0; }
  [[ "$ok" == 1 ]] || die "preflight failed"
  say "preflight ok"
}

cmd_reset_db() {
  running && die "stop ShopFlow first"
  rm -f "$DB_FILE"
  say "deleted $DB_FILE (re-seeded with the .env password on the next start)"
}

case "${1:-}" in
  setup) cmd_setup ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  check) cmd_check ;;
  reset-db) cmd_reset_db ;;
  run) shift; cmd_check; cd "$ROOT" && exec uv run agentic-qa "$@" ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
