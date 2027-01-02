# What stays up all the time, and everything that holds data.
#   terraform init -backend-config=backend.hcl     (copy backend.hcl.example)
terraform {
  backend "s3" {
    key          = "agentic-qa/base/terraform.tfstate"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "agentic-qa"
      env        = "staging"
      managed_by = "terraform"
    }
  }
}

# only for CloudFront's certificate
provider "aws" {
  alias  = "us_east_1"
  region = "us-east-1"

  default_tags {
    tags = {
      project    = "agentic-qa"
      env        = "staging"
      managed_by = "terraform"
    }
  }
}

locals {
  name        = "agentic-qa-staging"
  web_origins = concat(["https://${var.domain}"], var.extra_web_origins)
}

module "dns" {
  source    = "../modules/dns"
  domain    = var.domain
  providers = { aws = aws, aws.us_east_1 = aws.us_east_1 }
}

module "auth" {
  source      = "../modules/auth"
  name        = local.name
  web_origins = local.web_origins
}

module "storage" {
  source      = "../modules/storage"
  name        = local.name
  web_origins = local.web_origins
}

module "messaging" {
  source = "../modules/messaging"
  name   = local.name
}

module "web" {
  source          = "../modules/web"
  domain          = var.domain
  zone_id         = module.dns.zone_id
  certificate_arn = module.dns.web_certificate_arn
  name            = local.name
  config          = module.auth.web_config
  # as CSP_CONNECT in compose.yaml: sign-in, and the files that go straight to S3
  csp_connect = "${module.auth.csp_connect} ${module.storage.bucket_origin}"
}

module "network" {
  source = "../modules/network"
  name   = local.name
}

module "database" {
  source            = "../modules/database"
  name              = local.name
  subnet_ids        = module.network.private_subnet_ids
  security_group_id = module.network.security_group_ids["database"]
  kms_key_arn       = module.storage.kms_key_arn
  backup_days       = var.backup_days
}

module "chroma" {
  source            = "../modules/chroma"
  name              = "${local.name}-chroma"
  subnet            = module.network.private_subnets[0]
  security_group_id = module.network.security_group_ids["chroma"]
  kms_key_arn       = module.storage.kms_key_arn
}

# Only the places for the secrets. The values are put in by hand (aws secretsmanager
# put-secret-value), so that they are never in Terraform's state. Two, because the API and the
# worker may each read only their own.
resource "aws_secretsmanager_secret" "app" {
  for_each = toset(["api", "worker"])

  name        = "${local.name}/${each.key}"
  description = "SERVER_* settings of the ${each.key}, as one JSON object"
  kms_key_id  = module.storage.kms_key_arn
}
