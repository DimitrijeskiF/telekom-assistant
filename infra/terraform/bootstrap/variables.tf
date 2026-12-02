variable "project" {
  type        = string
  description = "Project name, used in resource names and tags"
  default     = "telekom"
}

variable "environment" {
  type        = string
  description = "Environment name"
  default     = "dev"
}

variable "region" {
  type        = string
  description = "AWS region"
  default     = "eu-central-1"
}

variable "account_id" {
  type        = string
  description = "AWS account this stack is allowed to touch"
  default     = "000000000000"

  validation {
    condition     = can(regex("^[0-9]{12}$", var.account_id))
    error_message = "account_id must be exactly 12 digits."
  }
}

variable "use_emulator" {
  type        = bool
  description = "True when running against AWS Emulator"
  default     = true
}
