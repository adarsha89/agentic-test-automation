variable "name" {
  type = string
}

variable "config" {
  description = "/config.json: public, never a secret."
  type = object({
    issuer       = string
    client_id    = string
    sign_up_url  = string
    sign_out_url = string
  })
}

variable "csp_connect" {
  description = "Other addresses the page may talk to, separated by spaces."
  type        = string
}

variable "domain" {
  type = string
}

variable "zone_id" {
  type = string
}

variable "certificate_arn" {
  description = "Of the domain, from us-east-1."
  type        = string
}
