output "web_config" {
  value = module.auth.web_config
}

output "local_env" {
  description = "For deploy/local/server.env: the local app with the Cognito login."
  value       = <<-EOT
    SERVER_OIDC_ISSUER=${module.auth.issuer}
    SERVER_OIDC_JWKS_URL=${module.auth.jwks_url}
    SERVER_OIDC_AUDIENCE=${module.auth.client_id}
    SERVER_OIDC_CLIENT_ID=${module.auth.client_id}
    WEB_SIGN_UP_URL=${module.auth.web_config.sign_up_url}
    WEB_SIGN_OUT_URL=${module.auth.web_config.sign_out_url}
    LOGIN_CSP="${module.auth.csp_connect}"
  EOT
}

output "web_address" {
  value = "https://${var.domain}"
}

output "web_bucket" {
  description = "infra/deploy_web.sh copies the built web app here."
  value       = module.web.bucket
}

output "app_env" {
  description = "Settings of the API and the worker on AWS (not secret)."
  value = {
    SERVER_AWS_REGION     = var.region
    SERVER_WEB_ORIGIN     = "https://${var.domain}"
    SERVER_BUCKET         = module.storage.bucket
    SERVER_RUNS_QUEUE     = module.messaging.queue_names["runs"]
    SERVER_INGEST_QUEUE   = module.messaging.queue_names["ingest"]
    SERVER_KMS_KEY        = module.storage.kms_key_alias
    SERVER_CHROMA_HOST    = module.chroma.address
    SERVER_OIDC_ISSUER    = module.auth.issuer
    SERVER_OIDC_JWKS_URL  = module.auth.jwks_url
    SERVER_OIDC_AUDIENCE  = module.auth.client_id
    SERVER_OIDC_CLIENT_ID = module.auth.client_id
  }
}

output "network" {
  description = "For the hourly stack."
  value = {
    vpc_id                 = module.network.vpc_id
    public_subnet_ids      = module.network.public_subnet_ids
    private_subnet_ids     = module.network.private_subnet_ids
    job_subnet_ids         = module.network.job_subnet_ids
    private_route_table_id = module.network.private_route_table_id
    security_group_ids     = module.network.security_group_ids
  }
}

output "database" {
  value = {
    address          = module.database.address
    identifier       = module.database.identifier
    admin_secret_arn = module.database.admin_secret_arn
  }
}

output "chroma_instance_id" {
  value = module.chroma.instance_id
}

output "name_servers" {
  description = "Four NS records for the app's name, to be made once where the domain's DNS is."
  value       = module.dns.name_servers
}

output "origin" {
  description = "For the hourly stack's load balancer."
  value       = module.dns.origin
}

output "domain" {
  value = {
    name    = var.domain
    zone_id = module.dns.zone_id
  }
}

output "csp_connect" {
  value = "${module.auth.csp_connect} ${module.storage.bucket_origin}"
}

output "secret_arns" {
  value = { for name, secret in aws_secretsmanager_secret.app : name => secret.arn }
}

output "kms_key_arn" {
  value = module.storage.kms_key_arn
}
