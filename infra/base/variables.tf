variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "extra_web_origins" {
  description = "Where else the web app runs: the local stack. The domain is always included."
  type        = list(string)
  default     = ["http://localhost:8080"]
}

variable "backup_days" {
  description = "The AWS Free plan refuses more than 1 (tried 2027-01-02). On a paid plan: 7."
  type        = number
  default     = 1
}

variable "domain" {
  description = "Where people open the app. A part of a domain whose DNS is elsewhere (see modules/dns)."
  type        = string
  default     = "agenticqa.adarshashetty.com"
}
