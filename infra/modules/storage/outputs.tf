output "bucket" {
  value = aws_s3_bucket.this.bucket
}

output "bucket_origin" {
  description = "Where the browser sends and gets files (src/agentic_qa_server/aws.py)."
  value       = "https://${aws_s3_bucket.this.bucket}.s3.${data.aws_region.current.region}.amazonaws.com"
}

output "kms_key_arn" {
  value = aws_kms_key.this.arn
}

output "kms_key_alias" {
  value = aws_kms_alias.this.name
}

output "cors_origins" {
  value = one(aws_s3_bucket_cors_configuration.this.cors_rule).allowed_origins
}
