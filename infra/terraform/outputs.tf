output "api_url" {
  description = "Public URL of the load balancer."
  value       = "${local.https_enabled ? "https" : "http"}://${aws_lb.main.dns_name}"
}

output "ecr_repository_url" {
  description = "Push the API image here (tag it with var.image_tag)."
  value       = aws_ecr_repository.api.repository_url
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  value = aws_ecs_service.api.name
}

output "migrate_task_definition" {
  description = "Run once per release before updating the service."
  value       = aws_ecs_task_definition.migrate.arn
}

output "migrate_run_task_network" {
  description = "Value for aws ecs run-task --network-configuration."
  value = jsonencode({
    awsvpcConfiguration = {
      subnets        = aws_subnet.private[*].id
      securityGroups = [aws_security_group.api.id]
      assignPublicIp = "DISABLED"
    }
  })
}

output "database_endpoint" {
  value = aws_db_instance.postgres.endpoint
}

output "alarm_topic_arn" {
  value = aws_sns_topic.alarms.arn
}
