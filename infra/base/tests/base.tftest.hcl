# The whole stack with a mock provider: no account, no cost. It checks how the parts fit together.
mock_provider "aws" {
  mock_data "aws_region" {
    defaults = { region = "ap-south-1" }
  }
  mock_data "aws_caller_identity" {
    defaults = { account_id = "111122223333" }
  }
  mock_resource "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::111122223333:role/mock" }
  }
  mock_resource "aws_lambda_function" {
    defaults = { arn = "arn:aws:lambda:ap-south-1:111122223333:function:mock" }
  }
  mock_resource "aws_kms_key" {
    defaults = { arn = "arn:aws:kms:ap-south-1:111122223333:key/11111111-2222-3333-4444-555555555555" }
  }
  mock_resource "aws_cognito_user_pool" {
    defaults = {
      id  = "ap-south-1_mock"
      arn = "arn:aws:cognito-idp:ap-south-1:111122223333:userpool/ap-south-1_mock"
    }
  }
  mock_resource "aws_cloudfront_function" {
    defaults = { arn = "arn:aws:cloudfront::111122223333:function/mock" }
  }
  mock_resource "aws_cloudfront_distribution" {
    defaults = {
      arn         = "arn:aws:cloudfront::111122223333:distribution/MOCK"
      domain_name = "d1.cloudfront.net"
    }
  }
  mock_resource "aws_acm_certificate" {
    defaults = {
      arn = "arn:aws:acm:ap-south-1:111122223333:certificate/mock"
      domain_validation_options = [{
        domain_name           = "mock"
        resource_record_name  = "_mock"
        resource_record_type  = "CNAME"
        resource_record_value = "_mock.acm-validations.aws"
      }]
    }
  }
  mock_data "aws_availability_zones" {
    defaults = { names = ["ap-south-1a", "ap-south-1b", "ap-south-1c"] }
  }
  mock_resource "aws_ebs_volume" {
    defaults = { id = "vol-0123456789abcdef0" }
  }
  mock_resource "aws_db_instance" {
    defaults = { arn = "arn:aws:rds:ap-south-1:111122223333:db:mock" }
  }
  mock_resource "aws_cloudwatch_event_rule" {
    defaults = { arn = "arn:aws:events:ap-south-1:111122223333:rule/mock" }
  }
  mock_resource "aws_sqs_queue" {
    defaults = { arn = "arn:aws:sqs:ap-south-1:111122223333:mock" }
  }
}

mock_provider "aws" {
  alias = "us_east_1"
  mock_resource "aws_acm_certificate" {
    defaults = {
      arn = "arn:aws:acm:us-east-1:111122223333:certificate/mock"
      domain_validation_options = [{
        domain_name           = "mock"
        resource_record_name  = "_mock"
        resource_record_type  = "CNAME"
        resource_record_value = "_mock.acm-validations.aws"
      }]
    }
  }
}

run "the_parts_fit_together" {
  command = apply

  assert {
    condition     = module.auth.callback_urls == toset(["https://agenticqa.adarshashetty.com/signed-in", "http://localhost:8080/signed-in"])
    error_message = "Login must work on the domain and still on the local stack."
  }
  assert {
    condition     = toset(module.storage.cors_origins) == toset(["https://agenticqa.adarshashetty.com", "http://localhost:8080"])
    error_message = "Both web apps must be able to upload."
  }
  assert {
    condition     = strcontains(module.web.csp, "connect-src 'self' https://cognito-idp.ap-south-1.amazonaws.com ") && strcontains(module.web.csp, " https://agentic-qa-staging-files-111122223333.s3.ap-south-1.amazonaws.com;")
    error_message = "The page must be allowed to reach Cognito and the files bucket."
  }
  assert {
    condition     = output.app_env.SERVER_RUNS_QUEUE == "agentic-qa-staging-runs" && output.app_env.SERVER_KMS_KEY == "alias/agentic-qa-staging"
    error_message = "The app finds its queue and key by these names."
  }
}

run "the_data_is_private" {
  command = apply

  assert {
    condition     = join(" ", module.network.allowed) == "api>database:5432 api>registry:443 egress>registry:443 runner>egress:3128 runner>registry:443 worker>chroma:8000 worker>database:5432 worker>egress:3129 worker>registry:443 worker>runner:8090 worker>runner:8931"
    error_message = "Jobs reach the proxy and the image registry only. Chroma has no password: only the worker."
  }
  assert {
    condition     = length(distinct(module.network.private_subnets[*].zone)) == 2
    error_message = "RDS needs two zones."
  }
  assert {
    condition     = output.app_env.SERVER_CHROMA_HOST == "10.40.128.10"
    error_message = "Chroma keeps its address when the server is replaced."
  }
}

run "the_domain" {
  command = apply

  assert {
    condition     = output.web_address == "https://agenticqa.adarshashetty.com" && output.app_env.SERVER_WEB_ORIGIN == output.web_address
    error_message = "People open the app on the domain."
  }
  assert {
    condition     = output.origin.name == "origin.agenticqa.adarshashetty.com"
    error_message = "CloudFront finds the load balancer by this fixed name."
  }
}

run "jobs_have_no_way_out" {
  command = apply

  assert {
    condition     = module.network.route_tables.jobs != module.network.route_tables.internet
    error_message = "Generated code must not run where there is a route to the internet."
  }
}
