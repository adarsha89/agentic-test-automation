output "vpc_id" {
  value = aws_vpc.this.id
}

output "public_subnet_ids" {
  value = aws_subnet.public[*].id
}

output "private_subnet_ids" {
  value = aws_subnet.private[*].id
}

output "job_subnet_ids" {
  value = aws_subnet.jobs[*].id
}

output "route_tables" {
  description = "For the test: the one of the jobs, and the one with the route to the internet."
  value       = { jobs = aws_route_table.jobs.id, internet = aws_route.internet.route_table_id }
}

output "private_subnets" {
  value = [for subnet in aws_subnet.private : { id = subnet.id, zone = subnet.availability_zone, cidr = subnet.cidr_block }]
}

output "private_route_table_id" {
  description = "The hourly stack adds the route to its NAT gateway here."
  value       = aws_route_table.private.id
}

output "security_group_ids" {
  value = { for key, group in aws_security_group.this : key => group.id }
}

output "allowed" {
  description = "Who may talk to whom, as from>to:port."
  value       = sort([for rule in local.allowed : "${rule.from}>${rule.to}:${rule.port}"])
}
