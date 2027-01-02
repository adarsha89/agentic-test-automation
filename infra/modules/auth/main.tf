# Login: a Cognito user pool with its own sign-in pages, in place of the local Keycloak.
# Anyone may sign up; an operator still has to enable the account (api/auth.py).

data "aws_region" "current" {}
data "aws_caller_identity" "current" {}

locals {
  # Prefixes are unique per region over all AWS customers; a hash does not show the account ID.
  domain_prefix = "${var.name}-${substr(sha256(data.aws_caller_identity.current.account_id), 0, 8)}"
  issuer        = "https://cognito-idp.${data.aws_region.current.region}.amazonaws.com/${aws_cognito_user_pool.this.id}"
  pages         = "https://${aws_cognito_user_pool_domain.this.domain}.auth.${data.aws_region.current.region}.amazoncognito.com"
}

resource "aws_cognito_user_pool" "this" {
  name                = var.name
  user_pool_tier      = "ESSENTIALS" # Lite cannot change access tokens
  deletion_protection = "ACTIVE"

  username_attributes      = ["email"]
  auto_verified_attributes = ["email"]

  username_configuration {
    case_sensitive = false
  }

  # Cannot be changed later: another required attribute means a new pool.
  schema {
    name                = "name"
    attribute_data_type = "String"
    required            = true
    mutable             = true
    string_attribute_constraints {
      min_length = "1"
      max_length = "200"
    }
  }

  password_policy {
    minimum_length                   = 12 # length instead of character rules
    require_lowercase                = false
    require_numbers                  = false
    require_symbols                  = false
    require_uppercase                = false
    temporary_password_validity_days = 7
  }

  # The old address counts until the new one is confirmed: invites go by email address.
  user_attribute_update_settings {
    attributes_require_verification_before_update = ["email"]
  }

  account_recovery_setting {
    recovery_mechanism {
      name     = "verified_email"
      priority = 1
    }
  }

  # Cognito's own sender: about 50 emails a day. Enough for staging; SES needs a domain.
  email_configuration {
    email_sending_account = "COGNITO_DEFAULT"
  }

  lambda_config {
    pre_token_generation_config {
      lambda_arn     = aws_lambda_function.pre_token.arn
      lambda_version = "V2_0" # V1 changes only the ID token
    }
  }
}

resource "aws_cognito_user_pool_client" "web" {
  name            = "${var.name}-web"
  user_pool_id    = aws_cognito_user_pool.this.id
  generate_secret = false # a browser can't keep one; PKCE protects the code

  allowed_oauth_flows_user_pool_client = true
  allowed_oauth_flows                  = ["code"]
  # not aws.cognito.signin.user.admin: with it a stolen token could change the account
  allowed_oauth_scopes         = ["openid", "email", "profile"]
  supported_identity_providers = ["COGNITO"]
  callback_urls                = [for origin in var.web_origins : "${origin}/signed-in"]
  logout_urls                  = var.web_origins

  # only what the sign-up page fills in
  read_attributes  = ["email", "email_verified", "name"]
  write_attributes = ["email", "name"]

  prevent_user_existence_errors = "ENABLED"
  enable_token_revocation       = true
  access_token_validity         = 5 # as Keycloak locally; renewed by itself
  id_token_validity             = 5
  refresh_token_validity        = 12
  token_validity_units {
    access_token  = "minutes"
    id_token      = "minutes"
    refresh_token = "hours"
  }
  refresh_token_rotation {
    feature                    = "ENABLED"
    retry_grace_period_seconds = 30
  }
}

resource "aws_cognito_user_pool_domain" "this" {
  domain                = local.domain_prefix
  user_pool_id          = aws_cognito_user_pool.this.id
  managed_login_version = 2
}

# Without a style the sign-in pages do not open.
resource "aws_cognito_managed_login_branding" "web" {
  user_pool_id                = aws_cognito_user_pool.this.id
  client_id                   = aws_cognito_user_pool_client.web.id
  use_cognito_provided_values = true
}

# --- the Lambda that completes the access token ---------------------------------------------
data "archive_file" "pre_token" {
  type        = "zip"
  source_file = "${path.module}/lambda/pre_token.py"
  output_path = "${path.module}/.build/pre_token.zip"
}

resource "aws_iam_role" "pre_token" {
  name = "${var.name}-pre-token"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "pre_token" {
  name              = "/aws/lambda/${var.name}-pre-token"
  retention_in_days = 30
}

resource "aws_iam_role_policy" "pre_token" {
  name = "logs"
  role = aws_iam_role.pre_token.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
      Resource = "${aws_cloudwatch_log_group.pre_token.arn}:*"
    }]
  })
}

resource "aws_lambda_function" "pre_token" {
  function_name    = "${var.name}-pre-token"
  role             = aws_iam_role.pre_token.arn
  runtime          = "python3.13"
  architectures    = ["arm64"]
  handler          = "pre_token.handler"
  filename         = data.archive_file.pre_token.output_path
  source_code_hash = data.archive_file.pre_token.output_base64sha256
  timeout          = 5 # Cognito gives up after 5 seconds
  depends_on       = [aws_cloudwatch_log_group.pre_token]
}

resource "aws_lambda_permission" "cognito" {
  statement_id  = "cognito"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.pre_token.function_name
  principal     = "cognito-idp.amazonaws.com"
  source_arn    = aws_cognito_user_pool.this.arn
}
