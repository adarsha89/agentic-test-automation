output "address" {
  value = local.address
}

output "instance_id" {
  description = "For up.sh and down.sh."
  value       = aws_instance.this.id
}
