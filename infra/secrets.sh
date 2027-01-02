#!/bin/sh
# Fill the two secrets of the app, only where they are still empty. Nothing is printed, and no
# value is on a command line, where other programs could see it.
set -eu
cd "$(dirname "$0")/base"
HOST=$(terraform output -json database | python3 -c 'import json,sys; print(json.load(sys.stdin)["address"])')
for role in api worker; do
  id="agentic-qa-staging/$role"
  if aws secretsmanager get-secret-value --secret-id "$id" --query Name --output text >/dev/null 2>&1; then
    echo "$id: kept"
    continue
  fi
  HOST="$HOST" ROLE="$role" python3 -c '
import json, os, secrets
role, host = os.environ["ROLE"], os.environ["HOST"]
url = f"postgresql+psycopg://aqa_{role}:{secrets.token_urlsafe(32)}@{host}/agentic_qa?sslmode=require"
found = {"SERVER_DATABASE_URL": url}
if role == "api":
    found["SERVER_STATE_SECRET"] = secrets.token_urlsafe(32)
print(json.dumps(found))' |
    aws secretsmanager put-secret-value --secret-id "$id" --secret-string file:///dev/stdin --query Name --output text
done
