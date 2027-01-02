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
  mock_resource "aws_cognito_user_pool" {
    defaults = {
      id  = "ap-south-1_mock"
      arn = "arn:aws:cognito-idp:ap-south-1:111122223333:userpool/ap-south-1_mock"
    }
  }
}

variables {
  name        = "agentic-qa-test"
  web_origins = ["http://localhost:8080", "https://d1.cloudfront.net"]
}

run "a_public_client_with_code_flow_only" {
  command = apply

  assert {
    condition     = aws_cognito_user_pool_client.web.generate_secret == false && aws_cognito_user_pool_client.web.allowed_oauth_flows == toset(["code"])
    error_message = "The browser client has no secret and uses only the code flow."
  }
  assert {
    condition     = !contains(aws_cognito_user_pool_client.web.allowed_oauth_scopes, "aws.cognito.signin.user.admin")
    error_message = "Tokens of the web app must not be able to change the account."
  }
  assert {
    condition     = aws_cognito_user_pool_client.web.callback_urls == toset(["http://localhost:8080/signed-in", "https://d1.cloudfront.net/signed-in"])
    error_message = "Each origin returns to /signed-in (web/src/auth.ts)."
  }
}

run "access_tokens_are_completed_by_the_lambda" {
  command = apply

  assert {
    condition     = aws_cognito_user_pool.this.lambda_config[0].pre_token_generation_config[0].lambda_version == "V2_0" && aws_cognito_user_pool.this.user_pool_tier == "ESSENTIALS"
    error_message = "Only V2 on the Essentials plan can change access tokens."
  }
  assert {
    condition     = aws_lambda_permission.cognito.source_arn == aws_cognito_user_pool.this.arn
    error_message = "Only this pool may call the Lambda."
  }
  assert {
    condition     = aws_cognito_user_pool.this.deletion_protection == "ACTIVE"
    error_message = "The pool holds every account: it must not be easy to delete."
  }
}

run "the_account_id_is_not_in_the_address" {
  command = apply

  assert {
    condition     = !strcontains(output.web_config.sign_up_url, "111122223333") && endswith(output.web_config.sign_up_url, ".amazoncognito.com/signup")
    error_message = "The sign-in address is public."
  }
}

run "an_origin_with_a_slash_is_rejected" {
  command = plan

  variables {
    web_origins = ["https://d1.cloudfront.net/"]
  }

  expect_failures = [var.web_origins]
}
