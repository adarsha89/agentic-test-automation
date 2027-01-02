variable "name" {
  type = string
}

variable "network" {
  description = "Output `network` of the base stack."
  type = object({
    vpc_id             = string
    public_subnet_ids  = list(string)
    job_subnet_ids     = list(string)
    security_group_ids = map(string)
  })
}

variable "images" {
  type = object({ server = string, runner = string })
}

variable "env" {
  description = "Output `app_env` of the base stack."
  type        = map(string)
}

variable "secret_arn" {
  type = string
}

variable "kms_key_arn" {
  type = string
}

variable "llm_provider" {
  description = "bedrock (the worker's role signs in) or anthropic (SERVER_ANTHROPIC_API_KEY in the secret)."
  type        = string
}

variable "chat_model" {
  description = "bedrock: an inference profile for India (in.…). anthropic: the API's model id."
  type        = string
}

variable "embedding_model" {
  type    = string
  default = "amazon.titan-embed-text-v2:0"
}

variable "github_app_id" {
  description = "null: no GitHub App. Else SERVER_GITHUB_PRIVATE_KEY must be in the secret."
  type        = string
  default     = null
}
