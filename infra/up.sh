#!/bin/sh
# Start the app on AWS. It costs money by the hour until ./infra/down.sh.
set -eu
cd "$(dirname "$0")"
[ -f hourly/images.auto.tfvars ] || { echo "First: ./infra/push_images.sh" >&2; exit 1; }
DB=agentic-qa-staging
state() { aws rds describe-db-instances --db-instance-identifier $DB --query 'DBInstances[0].DBInstanceStatus' --output text; }
[ "$(state)" != stopping ] || { echo "The database is still stopping: try again in a few minutes" >&2; exit 1; }
[ "$(state)" != stopped ] || aws rds start-db-instance --db-instance-identifier $DB --query 'DBInstance.DBInstanceStatus' --output text
./secrets.sh
echo "Waiting for the database (a few minutes)"
aws rds wait db-instance-available --db-instance-identifier $DB
terraform -chdir=hourly init -input=false -backend-config=backend.hcl >/dev/null
terraform -chdir=hourly apply -input=false "$@"
./setup_task.sh
ADDRESS=$(terraform -chdir=hourly output -raw web_address)
curl -fsS --retry 20 --retry-all-errors --retry-delay 5 "$ADDRESS/api/health" >/dev/null
echo "Running: $ADDRESS   Stop it with ./infra/down.sh"
