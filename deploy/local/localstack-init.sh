#!/bin/bash
# S3, SQS (each queue with a dead-letter queue) and KMS, as Terraform will create them on AWS.
set -euo pipefail
awslocal s3api create-bucket --bucket agentic-qa
awslocal s3api put-public-access-block --bucket agentic-qa --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
awslocal s3api put-bucket-cors --bucket agentic-qa --cors-configuration \
  '{"CORSRules":[{"AllowedOrigins":["'"${WEB_ORIGIN}"'"],"AllowedMethods":["POST","GET"],"AllowedHeaders":["*"],"MaxAgeSeconds":300}]}'
for q in agentic-qa-runs agentic-qa-ingest; do
  dead=$(awslocal sqs create-queue --queue-name "$q-dead" --query QueueUrl --output text)
  arn=$(awslocal sqs get-queue-attributes --queue-url "$dead" --attribute-names QueueArn --query Attributes.QueueArn --output text)
  # 500: a run waiting for its turn is looked at every 15 s and is not a failure
  awslocal sqs create-queue --queue-name "$q" --attributes \
    '{"RedrivePolicy":"{\"deadLetterTargetArn\":\"'"$arn"'\",\"maxReceiveCount\":\"500\"}","MessageRetentionPeriod":"1209600"}'
done
# a fixed key, so customers' secrets survive a restart of LocalStack
awslocal kms create-key --key-usage ENCRYPT_DECRYPT \
  --tags 'TagKey=_custom_key_material_,TagValue='"${KMS_KEY_MATERIAL}" 'TagKey=_custom_id_,TagValue=0f8d7a52-4c1e-4a6b-9a55-3c2f5f0f1a11'
awslocal kms create-alias --alias-name alias/agentic-qa --target-key-id 0f8d7a52-4c1e-4a6b-9a55-3c2f5f0f1a11
echo "agentic-qa resources ready"
