variable "name" {
  type = string
}

variable "web_origins" {
  description = "Pages that may upload to the bucket."
  type        = list(string)
}
