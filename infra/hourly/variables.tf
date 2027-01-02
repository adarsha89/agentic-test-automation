variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "image_tag" {
  description = "Written to images.auto.tfvars by infra/push_images.sh."
  type        = string

  validation {
    condition     = can(regex("^[0-9]{8}-[0-9]{6}$", var.image_tag))
    error_message = "A tag from infra/push_images.sh."
  }
}

variable "worker" {
  description = "Test runs on: needs the model (llm_provider) and the runner image."
  type        = bool
  default     = false
}

variable "llm_provider" {
  description = "bedrock: prompts stay in India. anthropic: they leave it, and the worker's secret needs SERVER_ANTHROPIC_API_KEY."
  type        = string
  default     = "bedrock"

  validation {
    condition     = contains(["bedrock", "anthropic"], var.llm_provider)
    error_message = "bedrock or anthropic."
  }
}

variable "github_app" {
  description = "The GitHub App's public values; null: public repositories only, no pull requests. Written to github.auto.tfvars by infra/set_github_app.py, which first puts its secrets in place."
  type        = object({ id = string, slug = string, client_id = string })
  default     = null
}
