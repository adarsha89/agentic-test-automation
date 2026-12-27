#!/bin/sh
# Three roles. The API and the worker don't own the tables and can't bypass row-level security.
set -eu
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
  -v api="$API_DB_PASSWORD" -v worker="$WORKER_DB_PASSWORD" -v owner="$OWNER_DB_PASSWORD" <<'SQL'
CREATE ROLE aqa_owner LOGIN PASSWORD :'owner' NOSUPERUSER NOBYPASSRLS;
CREATE ROLE aqa_api LOGIN PASSWORD :'api' NOSUPERUSER NOBYPASSRLS;
CREATE ROLE aqa_worker LOGIN PASSWORD :'worker' NOSUPERUSER NOBYPASSRLS;
GRANT aqa_worker TO aqa_owner;
CREATE DATABASE agentic_qa OWNER aqa_owner;
CREATE DATABASE keycloak;
REVOKE ALL ON DATABASE agentic_qa FROM PUBLIC;
REVOKE ALL ON DATABASE keycloak FROM PUBLIC;
GRANT CONNECT ON DATABASE agentic_qa TO aqa_api, aqa_worker;
SQL
