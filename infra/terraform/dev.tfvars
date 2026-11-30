environment = "dev"
aws_region  = "us-east-1"
vpc_cidr    = "10.20.0.0/16"
az_count    = 2

# One shared NAT gateway and a small single-AZ database keep dev cheap.
nat_gateway_per_az       = false
db_instance_class        = "db.t4g.micro"
db_multi_az              = false
db_backup_retention_days = 1
db_deletion_protection   = false

desired_count = 1
min_capacity  = 1
max_capacity  = 2

log_retention_days = 7
# No certificate: the load balancer serves HTTP. Do not load real data into dev.
certificate_arn = ""
