environment = "production"
aws_region  = "us-east-1"
vpc_cidr    = "10.40.0.0/16"
az_count    = 3

# Highly available: NAT gateway per AZ and a Multi-AZ database.
nat_gateway_per_az       = true
db_instance_class        = "db.t4g.medium"
db_multi_az              = true
db_backup_retention_days = 14
db_deletion_protection   = true

task_cpu      = 1024
task_memory   = 2048
desired_count = 3
min_capacity  = 3
max_capacity  = 12

log_retention_days = 90
# Required for production: an ACM certificate for the API hostname.
certificate_arn = "arn:aws:acm:us-east-1:123456789012:certificate/replace-with-your-certificate-id"
alarm_email     = ""
