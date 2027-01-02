output "issuer" {
  value = local.issuer
}

output "jwks_url" {
  value = "${local.issuer}/.well-known/jwks.json"
}

output "client_id" {
  description = "Also the audience of the access tokens."
  value       = aws_cognito_user_pool_client.web.id
}

output "web_config" {
  description = "The web app's /config.json."
  value = {
    issuer       = local.issuer
    client_id    = aws_cognito_user_pool_client.web.id
    sign_up_url  = "${local.pages}/signup"
    sign_out_url = "${local.pages}/logout"
  }
}

output "csp_connect" {
  description = "What the page's Content-Security-Policy must allow."
  value       = "https://cognito-idp.${data.aws_region.current.region}.amazonaws.com ${local.pages}"
}

output "callback_urls" {
  value = aws_cognito_user_pool_client.web.callback_urls
}
