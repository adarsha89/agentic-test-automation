variable "name" {
  type = string

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,40}$", var.name)) && !can(regex("aws|amazon|cognito", var.name))
    error_message = "Part of the sign-in address: a-z, 0-9 and '-', without aws, amazon or cognito."
  }
}

variable "web_origins" {
  description = "Where the web app runs, e.g. https://d123.cloudfront.net. No slash at the end."
  type        = list(string)

  validation {
    condition = length(var.web_origins) > 0 && alltrue([
      for origin in var.web_origins : can(regex("^(https://[a-z0-9.-]+|http://localhost)(:[0-9]+)?$", origin))
    ])
    error_message = "Each origin is https://host or http://localhost:port, without a path or a slash at the end."
  }
}
