# Plan-level tests with mocked providers: no AWS account or credentials needed.
#   terraform test   (or: tofu test)

mock_provider "aws" {
  mock_resource "aws_iam_role" {
    defaults = {
      arn = "arn:aws:iam::123456789012:role/mock"
    }
  }
  mock_resource "aws_sns_topic" {
    defaults = {
      arn = "arn:aws:sns:us-east-1:123456789012:mock"
    }
  }
  mock_data "aws_caller_identity" {
    defaults = {
      account_id = "123456789012"
    }
  }
  mock_data "aws_iam_policy_document" {
    defaults = {
      json = "{\"Version\":\"2012-10-17\",\"Statement\":[]}"
    }
  }
  mock_resource "aws_secretsmanager_secret" {
    defaults = {
      arn = "arn:aws:secretsmanager:us-east-1:123456789012:secret:app-abc"
    }
  }
  mock_resource "aws_lb" {
    defaults = {
      arn        = "arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/app/x/1"
      arn_suffix = "app/x/1"
      dns_name   = "x.elb.amazonaws.com"
    }
  }
  mock_resource "aws_lb_target_group" {
    defaults = {
      arn        = "arn:aws:elasticloadbalancing:us-east-1:123456789012:targetgroup/x/1"
      arn_suffix = "targetgroup/x/1"
    }
  }
  mock_resource "aws_ecr_repository" {
    defaults = {
      repository_url = "123456789012.dkr.ecr.us-east-1.amazonaws.com/rag-agent"
    }
  }
}

mock_provider "random" {}

override_resource {
  target = aws_db_instance.postgres
  values = {
    address  = "db.internal"
    endpoint = "db.internal:5432"
    port     = 5432
    master_user_secret = [{
      secret_arn    = "arn:aws:secretsmanager:us-east-1:123456789012:secret:master-abc"
      kms_key_id    = ""
      secret_status = "active"
    }]
  }
}

variables {
  availability_zones = ["us-east-1a", "us-east-1b", "us-east-1c"]
  environment        = "dev"
  vpc_cidr           = "10.20.0.0/16"
  db_instance_class  = "db.t4g.micro"
}

run "dev_network_is_self_contained" {
  command = apply

  assert {
    condition     = length(aws_subnet.private) == 2 && length(aws_subnet.public) == 2
    error_message = "Expected two public and two private subnets."
  }
  assert {
    condition     = alltrue([for s in aws_subnet.private : s.vpc_id == aws_vpc.main.id])
    error_message = "Private subnets must belong to the VPC created here."
  }
  assert {
    condition     = aws_db_subnet_group.main.subnet_ids == toset(aws_subnet.private[*].id)
    error_message = "The database must live in this VPC's private subnets."
  }
  assert {
    condition     = length(aws_nat_gateway.main) == 1
    error_message = "Dev uses one shared NAT gateway."
  }
  assert {
    condition     = length(aws_lb_listener.https) == 0 && aws_lb_listener.http.default_action[0].type == "forward"
    error_message = "Without a certificate, dev serves HTTP directly."
  }
}

run "database_is_private_encrypted_and_managed" {
  command = plan

  assert {
    condition     = aws_db_instance.postgres.publicly_accessible == false
    error_message = "Database must not be publicly accessible."
  }
  assert {
    condition     = aws_db_instance.postgres.storage_encrypted == true
    error_message = "Database storage must be encrypted."
  }
  assert {
    condition     = aws_db_instance.postgres.manage_master_user_password == true
    error_message = "The master password must be managed by RDS in Secrets Manager, not in tfvars."
  }
}

run "api_runs_as_non_owner_role_with_secrets_injected" {
  command = apply

  assert {
    condition     = strcontains(aws_secretsmanager_secret_version.app_database_url.secret_string, "postgresql+psycopg://rag_app:")
    error_message = "The API must connect as the non-owner role so Row-Level Security applies."
  }
  assert {
    condition     = strcontains(aws_secretsmanager_secret_version.app_database_url.secret_string, "sslmode=require")
    error_message = "The API must use TLS to the database."
  }
  assert {
    condition = (
      !strcontains(aws_ecs_task_definition.api.container_definitions, "rag_app:")
      && strcontains(aws_ecs_task_definition.api.container_definitions, "APP_DATABASE_URL")
      && strcontains(aws_ecs_task_definition.api.container_definitions, "APP_AUDIT_HMAC_KEY")
    )
    error_message = "Secrets must be injected by reference, never written into the task definition."
  }
  assert {
    condition     = strcontains(aws_ecs_task_definition.api.container_definitions, "\"APP_ENABLE_BOOTSTRAP_ADMIN\",\"value\":\"false\"")
    error_message = "Bootstrap admin must be disabled in deployed environments."
  }
  assert {
    condition     = aws_ecs_service.api.network_configuration[0].assign_public_ip == false
    error_message = "API tasks must run in private subnets without public IPs."
  }
  assert {
    condition     = aws_ecs_service.api.deployment_circuit_breaker[0].rollback == true
    error_message = "Failed deployments must roll back automatically."
  }
  assert {
    condition     = aws_lb_target_group.api.health_check[0].path == "/health/ready"
    error_message = "Traffic must only reach tasks that can reach the database."
  }
}

run "autoscaling_tracks_cpu_and_requests" {
  command = plan

  assert {
    condition     = aws_appautoscaling_target.api.min_capacity == 2 && aws_appautoscaling_target.api.max_capacity == 6
    error_message = "Autoscaling bounds should follow the variables."
  }
  assert {
    condition     = aws_appautoscaling_policy.cpu.target_tracking_scaling_policy_configuration[0].target_value == 60
    error_message = "CPU target tracking should default to 60%."
  }
}

run "production_is_highly_available_and_https_only" {
  command = apply

  variables {
    environment            = "production"
    vpc_cidr               = "10.40.0.0/16"
    az_count               = 3
    nat_gateway_per_az     = true
    db_multi_az            = true
    db_instance_class      = "db.t4g.medium"
    certificate_arn        = "arn:aws:acm:us-east-1:123456789012:certificate/test"
    db_deletion_protection = true
  }

  assert {
    condition     = length(aws_nat_gateway.main) == 3
    error_message = "Production needs a NAT gateway per AZ."
  }
  assert {
    condition     = aws_db_instance.postgres.multi_az && aws_db_instance.postgres.deletion_protection
    error_message = "Production database must be Multi-AZ and deletion protected."
  }
  assert {
    condition     = length(aws_lb_listener.https) == 1 && aws_lb_listener.http.default_action[0].type == "redirect"
    error_message = "Production must serve HTTPS and redirect HTTP."
  }
  assert {
    condition     = aws_lb.main.drop_invalid_header_fields
    error_message = "The ALB must drop invalid headers."
  }
}

run "rejects_unknown_environment" {
  command = plan

  variables {
    environment = "qa"
  }

  expect_failures = [var.environment]
}
