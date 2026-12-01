terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  # Configure remote state per environment, for example:
  #   terraform init -backend-config="bucket=my-tf-state" \
  #     -backend-config="key=rag-agent/production.tfstate" -backend-config="region=us-east-1" \
  #     -backend-config="use_lockfile=true" -backend-config="encrypt=true"
  # State contains generated secrets (JWT, audit and database passwords), so the bucket must
  # be private, encrypted and versioned.
  backend "s3" {}
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = "grounded-agent-platform"
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

locals {
  name = "rag-agent-${var.environment}"
  azs = slice(
    length(var.availability_zones) > 0 ? var.availability_zones : data.aws_availability_zones.available.names,
    0,
    var.az_count,
  )
}

data "aws_availability_zones" "available" {
  state = "available"
}

data "aws_caller_identity" "current" {}
