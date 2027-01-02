output "worker_env" {
  value = local.worker_env
}

output "worker_secrets" {
  description = "For the test: names only."
  value       = local.worker_secrets
}

output "policy" {
  value = aws_iam_role_policy.worker.policy
}

output "runner" {
  description = "For the test: what a job is given."
  value = {
    task_role = aws_ecs_task_definition.runner.task_role_arn
    settings  = try(jsondecode(aws_ecs_task_definition.runner.container_definitions)[0].environment, [])
  }
}
