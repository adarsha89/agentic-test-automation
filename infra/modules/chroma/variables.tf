variable "name" {
  type = string
}

variable "subnet" {
  type = object({ id = string, zone = string, cidr = string })
}

variable "security_group_id" {
  type = string
}

variable "kms_key_arn" {
  type = string
}

variable "image" {
  description = "By digest: always exactly this one. As in compose.yaml."
  type        = string
  default     = "chromadb/chroma:1.5.9@sha256:1e0b73a187a28757c572acba508c46f48c9e8b0acaf5c20e6d95cdedce1acdf6"

  validation {
    condition     = can(regex("@sha256:[0-9a-f]{64}$", var.image))
    error_message = "The image needs its digest."
  }
}

variable "disk_gb" {
  type    = number
  default = 10
}
