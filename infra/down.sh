#!/bin/sh
# Stop what costs by the hour. All data stays: accounts, organisations, files.
set -eu
cd "$(dirname "$0")"
terraform -chdir=hourly init -input=false -backend-config=backend.hcl >/dev/null
terraform -chdir=hourly destroy -input=false "$@"
DB=agentic-qa-staging
if [ "$(aws rds describe-db-instances --db-instance-identifier $DB --query 'DBInstances[0].DBInstanceStatus' --output text)" = available ]; then
  aws rds stop-db-instance --db-instance-identifier $DB --query 'DBInstance.DBInstanceStatus' --output text
fi
echo "Stopped. Start again with ./infra/up.sh"
