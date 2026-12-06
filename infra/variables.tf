variable "region" {
  description = "AWS region containing the existing VPC and ACM certificate."
  type        = string
  default     = "us-west-2"
}

variable "name" {
  description = "Resource name prefix, up to 26 characters."
  type        = string
  default     = "label-assistant"
  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,24}[a-z0-9]$", var.name))
    error_message = "Use 2–26 lowercase letters, digits or hyphens. Begin with a letter and end with an alphanumeric character."
  }
}

variable "vpc_id" {
  description = "Existing VPC with DNS resolution and hostnames enabled."
  type        = string
}

variable "public_subnet_ids" {
  description = "Public subnets with an Internet Gateway route, spanning at least two availability zones."
  type        = set(string)
  validation {
    condition     = length(var.public_subnet_ids) >= 2
    error_message = "Provide at least two public subnets in distinct availability zones."
  }
}

variable "database_subnet_ids" {
  description = "Private RDS subnets across at least two availability zones."
  type        = set(string)
  validation {
    condition     = length(var.database_subnet_ids) >= 2
    error_message = "Provide at least two private subnets in distinct availability zones."
  }
}

variable "certificate_arn" {
  description = "ARN of an issued ACM certificate for the user-facing hostname."
  type        = string
}

variable "image" {
  description = "Existing same-account ECR Linux ARM64 image referenced by digest."
  type        = string
  validation {
    condition     = can(regex("@sha256:[0-9a-f]{64}$", var.image))
    error_message = "Provide a container image by SHA-256 digest."
  }
}
