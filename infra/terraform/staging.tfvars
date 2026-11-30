environment = "staging"
aws_region  = "us-east-1"
vpc_cidr    = "10.30.0.0/16"
az_count    = 2

nat_gateway_per_az       = false
db_instance_class        = "db.t4g.small"
db_multi_az              = false
db_backup_retention_days = 7
db_deletion_protection   = true

desired_count = 2
min_capacity  = 2
max_capacity  = 4

log_retention_days = 30
# Set to an ACM certificate ARN for the staging hostname to enable HTTPS.
certificate_arn = ""
