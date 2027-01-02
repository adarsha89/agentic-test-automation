output "state_bucket" {
  description = "Put this in backend.hcl of the other stacks."
  value       = aws_s3_bucket.state.bucket
}

output "budget_has_alerts" {
  value = var.alert_email != null
}
