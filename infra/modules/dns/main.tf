# The app's own part of the domain. The domain itself stays at Cloudflare, where four NS records
# hand this part over (output name_servers). Until then the certificates can't be issued.

resource "aws_route53_zone" "this" {
  name = var.domain

  lifecycle {
    prevent_destroy = true # a new zone has other name servers: Cloudflare would need new records
  }
}

# CloudFront takes certificates only from us-east-1, wherever the app runs.
resource "aws_acm_certificate" "web" {
  provider          = aws.us_east_1
  domain_name       = var.domain
  validation_method = "DNS"

  lifecycle {
    create_before_destroy = true
  }
}

# For the load balancer. Its name stays the same when the hourly stack makes a new one.
resource "aws_acm_certificate" "origin" {
  domain_name       = "origin.${var.domain}"
  validation_method = "DNS"

  lifecycle {
    create_before_destroy = true
  }
}

locals {
  proofs = {
    web    = one(aws_acm_certificate.web.domain_validation_options)
    origin = one(aws_acm_certificate.origin.domain_validation_options)
  }
}

resource "aws_route53_record" "proof" {
  for_each = toset(["web", "origin"])

  zone_id = aws_route53_zone.this.zone_id
  name    = local.proofs[each.key].resource_record_name
  type    = local.proofs[each.key].resource_record_type
  records = [local.proofs[each.key].resource_record_value]
  ttl     = 300
}

# These wait until the certificates are issued.
resource "aws_acm_certificate_validation" "web" {
  provider                = aws.us_east_1
  certificate_arn         = aws_acm_certificate.web.arn
  validation_record_fqdns = [aws_route53_record.proof["web"].fqdn]

  timeouts {
    create = "15m"
  }
}

resource "aws_acm_certificate_validation" "origin" {
  certificate_arn         = aws_acm_certificate.origin.arn
  validation_record_fqdns = [aws_route53_record.proof["origin"].fqdn]

  timeouts {
    create = "15m"
  }
}
