variable "name" {
  description = "Repository name, e.g. \"agentic-qa-dev\"."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9._/-]{1,254}$", var.name))
    error_message = "ECR repository names are lower-case: a-z, 0-9, '.', '_', '-', '/'."
  }
}

variable "kms_key_arn" {
  description = "Customer-managed key for the images; null = AES256 (AWS-owned key)."
  type        = string
  default     = null

  validation {
    condition     = var.kms_key_arn == null || can(regex("^arn:aws[a-z-]*:kms:", var.kms_key_arn))
    error_message = "kms_key_arn must be a KMS key ARN or null."
  }
}

variable "keep_images" {
  description = "How many images to keep (how far back you can roll back)."
  type        = number
  default     = 10

  validation {
    condition     = var.keep_images >= 3 && var.keep_images <= 100
    error_message = "keep_images must be 3-100."
  }
}

variable "force_delete" {
  description = "true = `terraform destroy` deletes the repository even with images in it."
  type        = bool
  default     = false
}
