variable "project" {
  type    = string
  default = "agentic-qa"
}

variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "monthly_budget_usd" {
  type    = number
  default = 30
}

variable "alert_email" {
  description = "Gets the budget alerts. Set it in terraform.tfvars (git-ignored); null = a budget without alerts."
  type        = string
  default     = null
}
