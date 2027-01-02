output "zone_id" {
  value = aws_route53_zone.this.zone_id
}

output "name_servers" {
  value = aws_route53_zone.this.name_servers
}

output "web_certificate_arn" {
  value = aws_acm_certificate_validation.web.certificate_arn
}

output "origin" {
  description = "For the hourly stack's load balancer."
  value = {
    name            = aws_acm_certificate.origin.domain_name
    certificate_arn = aws_acm_certificate_validation.origin.certificate_arn
  }
}
