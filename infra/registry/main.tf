# The image registry, applied before everything else: the other stacks need the images.
# web: only while the load balancer serves the web app. With CloudFront it is files in S3.
#   terraform init -backend-config=backend.hcl     (copy backend.hcl.example)
terraform {
  backend "s3" {
    key          = "agentic-qa/registry/terraform.tfstate"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "agentic-qa"
      env        = "shared"
      managed_by = "terraform"
    }
  }
}

module "image" {
  source   = "../modules/registry"
  for_each = toset(["server", "runner", "web"])

  name        = "agentic-qa-${each.key}"
  keep_images = 3 # the runner is almost 4 GB unpacked, and storage is billed
}
