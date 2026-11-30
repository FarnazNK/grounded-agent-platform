variable "environment" {
  description = "Deployment environment name."
  type        = string

  validation {
    condition     = contains(["dev", "staging", "production"], var.environment)
    error_message = "environment must be dev, staging or production."
  }
}

variable "aws_region" {
  description = "AWS region."
  type        = string
  default     = "us-east-1"
}

# --- Network -------------------------------------------------------------------------------

variable "vpc_cidr" {
  description = "CIDR block for the VPC. Public and private subnets are carved from it."
  type        = string
}

variable "az_count" {
  description = "Number of availability zones to span (2 or 3)."
  type        = number
  default     = 2

  validation {
    condition     = var.az_count >= 2 && var.az_count <= 3
    error_message = "az_count must be 2 or 3 (RDS and the ALB need at least two zones)."
  }
}

variable "availability_zones" {
  description = "Zones to use, in order. Empty picks the first az_count available zones."
  type        = list(string)
  default     = []
}

variable "nat_gateway_per_az" {
  description = "One NAT gateway per AZ (highly available) instead of a single shared one."
  type        = bool
  default     = false
}

# --- Database ------------------------------------------------------------------------------

variable "db_instance_class" {
  description = "RDS instance class."
  type        = string
}

variable "db_engine_version" {
  description = "PostgreSQL major version (pgvector is available on RDS for 15 and later)."
  type        = string
  default     = "16"
}

variable "db_allocated_storage_gb" {
  description = "Initial RDS storage in GiB."
  type        = number
  default     = 20
}

variable "db_max_allocated_storage_gb" {
  description = "Upper bound for RDS storage autoscaling in GiB."
  type        = number
  default     = 100
}

variable "db_multi_az" {
  description = "Run a synchronous standby in a second AZ."
  type        = bool
  default     = false
}

variable "db_backup_retention_days" {
  description = "Automated backup retention in days."
  type        = number
  default     = 7
}

variable "db_deletion_protection" {
  description = "Block accidental deletion of the database (and take a final snapshot)."
  type        = bool
  default     = true
}

variable "db_master_username" {
  description = "RDS master user. It owns the schema and runs migrations; the API never uses it."
  type        = string
  default     = "rag_owner"
}

variable "db_app_username" {
  description = "Ordinary role the API connects as. It cannot bypass Row-Level Security."
  type        = string
  default     = "rag_app"
}

# --- Application ---------------------------------------------------------------------------

variable "image_tag" {
  description = "Tag of the API image in the ECR repository created here."
  type        = string
  default     = "latest"
}

variable "task_cpu" {
  description = "Fargate task CPU units."
  type        = number
  default     = 512
}

variable "task_memory" {
  description = "Fargate task memory in MiB."
  type        = number
  default     = 1024
}

variable "desired_count" {
  description = "Initial number of API tasks."
  type        = number
  default     = 2
}

variable "min_capacity" {
  description = "Minimum number of API tasks for autoscaling."
  type        = number
  default     = 2
}

variable "max_capacity" {
  description = "Maximum number of API tasks for autoscaling."
  type        = number
  default     = 6
}

variable "cpu_target_percent" {
  description = "Average CPU the service scales to keep."
  type        = number
  default     = 60
}

variable "requests_per_target" {
  description = "ALB requests per task per minute the service scales to keep."
  type        = number
  default     = 600
}

variable "app_environment" {
  description = "Extra non-secret APP_* environment variables for the API container."
  type        = map(string)
  default = {
    APP_LLM_PROVIDER       = "deterministic"
    APP_EMBEDDING_PROVIDER = "deterministic"
    APP_LOG_LEVEL          = "INFO"
  }
}

variable "llm_api_key_secret_arn" {
  description = "Optional Secrets Manager ARN holding the model provider API key (for example ANTHROPIC_API_KEY)."
  type        = string
  default     = ""
}

variable "llm_api_key_env_name" {
  description = "Environment variable name the model provider key is exposed as."
  type        = string
  default     = "ANTHROPIC_API_KEY"
}

# --- Edge and operations -------------------------------------------------------------------

variable "certificate_arn" {
  description = "ACM certificate for HTTPS on the load balancer. Empty serves HTTP only (dev)."
  type        = string
  default     = ""
}

variable "allowed_ingress_cidrs" {
  description = "CIDR blocks allowed to reach the load balancer."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "log_retention_days" {
  description = "CloudWatch Logs retention for API and migration logs."
  type        = number
  default     = 30
}

variable "alarm_email" {
  description = "Optional email subscribed to the alarm topic (confirm the subscription by email)."
  type        = string
  default     = ""
}
