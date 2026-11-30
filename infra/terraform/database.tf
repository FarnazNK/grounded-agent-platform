# PostgreSQL 16 with pgvector. Two roles keep Row-Level Security effective:
#   * the master user (RDS-managed password in Secrets Manager) owns the schema and runs
#     migrations from the one-off "migrate" task;
#   * the API connects as db_app_username, an ordinary role with DML grants only, which the
#     migrate task creates with scripts/bootstrap_database.py.

resource "aws_db_subnet_group" "main" {
  name       = local.name
  subnet_ids = aws_subnet.private[*].id
  tags       = { Name = local.name }
}

resource "aws_db_parameter_group" "postgres" {
  name   = "${local.name}-pg${var.db_engine_version}"
  family = "postgres${var.db_engine_version}"

  parameter {
    name  = "rds.force_ssl"
    value = "1"
  }

  parameter {
    name  = "log_min_duration_statement"
    value = "1000"
  }
}

resource "aws_db_instance" "postgres" {
  identifier     = local.name
  engine         = "postgres"
  engine_version = var.db_engine_version
  instance_class = var.db_instance_class

  db_name                             = "rag_agent"
  username                            = var.db_master_username
  manage_master_user_password         = true
  iam_database_authentication_enabled = false

  allocated_storage     = var.db_allocated_storage_gb
  max_allocated_storage = var.db_max_allocated_storage_gb
  storage_type          = "gp3"
  storage_encrypted     = true

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.db.id]
  publicly_accessible    = false
  multi_az               = var.db_multi_az
  parameter_group_name   = aws_db_parameter_group.postgres.name

  backup_retention_period         = var.db_backup_retention_days
  copy_tags_to_snapshot           = true
  deletion_protection             = var.db_deletion_protection
  skip_final_snapshot             = !var.db_deletion_protection
  final_snapshot_identifier       = var.db_deletion_protection ? "${local.name}-final" : null
  auto_minor_version_upgrade      = true
  performance_insights_enabled    = true
  enabled_cloudwatch_logs_exports = ["postgresql"]
  apply_immediately               = var.environment != "production"
}

# --- Application secrets -------------------------------------------------------------------
# Generated here and injected into tasks by ECS; they never appear in task definitions,
# logs or tfvars. They do live in Terraform state, which must therefore be encrypted.

resource "random_password" "app_db" {
  length  = 40
  special = false
}

resource "random_password" "jwt" {
  length  = 64
  special = false
}

resource "random_password" "audit_hmac" {
  length  = 64
  special = false
}

resource "aws_secretsmanager_secret" "app_database_url" {
  name                    = "${local.name}/app-database-url"
  description             = "SQLAlchemy URL for the API's non-owner database role"
  recovery_window_in_days = var.environment == "production" ? 30 : 0
}

resource "aws_secretsmanager_secret_version" "app_database_url" {
  secret_id = aws_secretsmanager_secret.app_database_url.id
  secret_string = format(
    "postgresql+psycopg://%s:%s@%s/%s?sslmode=require",
    var.db_app_username,
    random_password.app_db.result,
    aws_db_instance.postgres.endpoint,
    aws_db_instance.postgres.db_name,
  )
}

resource "aws_secretsmanager_secret" "app_db_password" {
  name                    = "${local.name}/app-db-password"
  description             = "Password the migrate task sets on the API database role"
  recovery_window_in_days = var.environment == "production" ? 30 : 0
}

resource "aws_secretsmanager_secret_version" "app_db_password" {
  secret_id     = aws_secretsmanager_secret.app_db_password.id
  secret_string = random_password.app_db.result
}

resource "aws_secretsmanager_secret" "jwt" {
  name                    = "${local.name}/jwt-secret"
  recovery_window_in_days = var.environment == "production" ? 30 : 0
}

resource "aws_secretsmanager_secret_version" "jwt" {
  secret_id     = aws_secretsmanager_secret.jwt.id
  secret_string = random_password.jwt.result
}

resource "aws_secretsmanager_secret" "audit_hmac" {
  name                    = "${local.name}/audit-hmac-key"
  recovery_window_in_days = var.environment == "production" ? 30 : 0
}

resource "aws_secretsmanager_secret_version" "audit_hmac" {
  secret_id     = aws_secretsmanager_secret.audit_hmac.id
  secret_string = random_password.audit_hmac.result
}
