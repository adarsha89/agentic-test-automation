output "bucket" {
  value = aws_s3_bucket.this.bucket
}

output "csp" {
  value = aws_cloudfront_response_headers_policy.this.security_headers_config[0].content_security_policy[0].content_security_policy
}
