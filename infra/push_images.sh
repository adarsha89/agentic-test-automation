#!/bin/sh
# Build the images for AWS (arm64) and push them. infra/up.sh then uses them.
set -eu
cd "$(dirname "$0")/.."
REGION=ap-south-1
REGISTRY=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$REGION.amazonaws.com
TAG=$(date -u +%Y%m%d-%H%M%S)
docker build --platform linux/arm64 --provenance=false --target server -t "$REGISTRY/agentic-qa-server:$TAG" .
docker build --platform linux/arm64 --provenance=false --target runner -t "$REGISTRY/agentic-qa-runner:$TAG" .
docker build --platform linux/arm64 --provenance=false -f web/Dockerfile -t "$REGISTRY/agentic-qa-web:$TAG" .
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin "$REGISTRY"
docker push -q "$REGISTRY/agentic-qa-server:$TAG"
docker push -q "$REGISTRY/agentic-qa-runner:$TAG" # 4 GB the first time, then only what changed
docker push -q "$REGISTRY/agentic-qa-web:$TAG"
echo "image_tag = \"$TAG\"" > infra/hourly/images.auto.tfvars
echo "Pushed $TAG"
