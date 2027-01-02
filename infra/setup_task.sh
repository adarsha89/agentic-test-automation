#!/bin/sh
# Run agentic_qa_server.db.setup inside AWS's network and show its output.
#   ./infra/setup_task.sh                          roles, database, migrations (up.sh does it)
#   ./infra/setup_task.sh list                     every account
#   ./infra/setup_task.sh super-admin EMAIL        as deploy/local/accounts.sh
set -eu
cd "$(dirname "$0")/hourly"
export SETUP="$(terraform output -json setup)"
get() { python3 -c 'import json,os,sys; print(json.loads(os.environ["SETUP"])[sys.argv[1]])' "$1"; }
OVERRIDES=$(python3 -c 'import json,sys; print(json.dumps({"containerOverrides":[{"name":"setup","command":sys.argv[1:]}]} if sys.argv[1:] else {}))' "$@")
CLUSTER=$(get cluster)
TASK=$(aws ecs run-task --cluster "$CLUSTER" --task-definition "$(get task)" --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$(get subnet)],securityGroups=[$(get group)],assignPublicIp=ENABLED}" \
  --overrides "$OVERRIDES" --query 'tasks[0].taskArn' --output text)
aws ecs wait tasks-stopped --cluster "$CLUSTER" --tasks "$TASK"
aws logs get-log-events --log-group-name "$(get logs)" --log-stream-name "setup/setup/${TASK##*/}" \
  --start-from-head --query 'events[].message' --output text | tr '\t' '\n' || true
CODE=$(aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK" --query 'tasks[0].containers[0].exitCode' --output text)
[ "$CODE" = 0 ] || {
  aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK" --query 'tasks[0].stoppedReason' --output text >&2
  echo "The setup task failed (exit code $CODE)" >&2
  exit 1
}
