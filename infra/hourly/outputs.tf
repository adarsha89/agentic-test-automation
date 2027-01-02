output "web_address" {
  value = "https://${local.base.domain.name}"
}

output "setup" {
  description = "What infra/setup_task.sh needs to start the setup task."
  value = {
    cluster = aws_ecs_cluster.this.name
    task    = aws_ecs_task_definition.setup.family
    subnet  = local.base.network.public_subnet_ids[0]
    group   = local.base.network.security_group_ids.api
    logs    = aws_cloudwatch_log_group.this["setup"].name
  }
}
