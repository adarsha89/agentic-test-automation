#!/bin/sh
# Build the web app and put it on AWS (infra/base must be applied).
#   ./infra/deploy_web.sh
# New files first and index.html last, so nobody gets a page whose files are not there yet.
# Old files stay: a tab that is still open asks for them.
set -eu
cd "$(dirname "$0")/.."
BUCKET=$(terraform -chdir=infra/base output -raw web_bucket)
npm --prefix web run build
aws s3 cp web/dist/assets "s3://$BUCKET/assets" --recursive --only-show-errors \
  --cache-control "public, max-age=31536000, immutable"
aws s3 cp web/dist/index.html "s3://$BUCKET/index.html" --only-show-errors --cache-control no-cache
echo "Deployed: $(terraform -chdir=infra/base output -raw web_address)"
