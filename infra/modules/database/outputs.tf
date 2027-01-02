output "address" {
  value = aws_db_instance.this.address
}

output "identifier" {
  description = "For up.sh and down.sh."
  value       = aws_db_instance.this.identifier
}

output "admin_secret_arn" {
  value = one(aws_db_instance.this.master_user_secret[*].secret_arn)
}
