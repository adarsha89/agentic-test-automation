# What makes test runs work. All of it costs by the hour and holds no data.
#
#   worker --run_task--> runner (one task per job, no AWS role, no route to the internet)
#     |                     |  its only way out
#     +-- sets the rules -> egress proxy --> the customer's test site
#
# Worker and egress proxy have a public address instead of a NAT gateway; nothing can come in.

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  account = data.aws_caller_identity.current.account_id
  region  = data.aws_region.current.region
  groups  = var.network.security_group_ids
  logs = {
    for name, group in aws_cloudwatch_log_group.this : name => {
      logDriver = "awslogs"
      options = {
        awslogs-group         = group.name
        awslogs-region        = local.region
        awslogs-stream-prefix = name
      }
    }
  }
  # Fargate has no tmpfs; the image's VOLUMEs are writable for its user
  writable = [
    { sourceVolume = "tmp", containerPath = "/tmp", readOnly = false },
    { sourceVolume = "sandbox", containerPath = "/app/sandbox", readOnly = false },
  ]
  hardened = {
    essential              = true
    readonlyRootFilesystem = true
    linuxParameters        = { capabilities = { add = [], drop = ["ALL"] } } # add: else a change in every plan
  }
}

# --- the private way to the image registry: the runner has no other ------------------------------
resource "aws_vpc_endpoint" "registry" {
  for_each = toset(["ecr.api", "ecr.dkr"])

  vpc_id              = var.network.vpc_id
  service_name        = "com.amazonaws.${local.region}.${each.key}"
  vpc_endpoint_type   = "Interface"
  private_dns_enabled = true
  subnet_ids          = [var.network.job_subnet_ids[0]] # one zone: paid by the hour and zone
  security_group_ids  = [local.groups["registry"]]
  tags                = { Name = "${var.name}-${each.key}" }

  # only reading our own images, whoever asks: code in a runner can't carry data out with this
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Principal = "*", Action = "ecr:GetAuthorizationToken", Resource = "*" },
      {
        Effect    = "Allow"
        Principal = "*"
        Action    = ["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource  = "arn:aws:ecr:${local.region}:${local.account}:repository/agentic-qa-*"
      },
    ]
  })
}

# A cluster of its own: the worker may stop tasks here, and never the website.
resource "aws_ecs_cluster" "jobs" {
  name = "${var.name}-jobs"
}

resource "aws_cloudwatch_log_group" "this" {
  for_each = toset(["worker", "egress"])

  name              = "/${var.name}/${each.key}"
  retention_in_days = 30
}

# --- a job ----------------------------------------------------------------------------------------
resource "aws_ecs_task_definition" "runner" {
  family                   = "${var.name}-runner"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 2048 # as the launcher's containers
  memory                   = 4096 # the least Fargate has with 2 CPUs
  execution_role_arn       = aws_iam_role.start["runner"].arn
  # no task_role_arn: hostile code runs here

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }
  volume { name = "tmp" }
  volume { name = "sandbox" }

  container_definitions = jsonencode([merge(local.hardened, {
    name         = "runner"
    image        = var.images.runner
    command      = ["python", "-m", "agentic_qa_server.isolation.serve"]
    mountPoints  = local.writable
    portMappings = [{ containerPort = 8090, hostPort = 8090, protocol = "tcp" }, { containerPort = 8931, hostPort = 8931, protocol = "tcp" }]
    # no logs: a log group would need another paid endpoint. The reason of a failure goes to the
    # worker, which logs it
  })])
}

# --- the jobs' way out ------------------------------------------------------------------------------
resource "aws_ecs_task_definition" "egress" {
  family                   = "${var.name}-egress"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.start["egress"].arn

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }

  container_definitions = jsonencode([merge(local.hardened, {
    name             = "egress"
    image            = var.images.server
    command          = ["python", "-m", "agentic_qa_server.isolation.shared_egress"]
    portMappings     = [{ containerPort = 3128, hostPort = 3128, protocol = "tcp" }, { containerPort = 3129, hostPort = 3129, protocol = "tcp" }]
    logConfiguration = local.logs.egress
  })])
}

resource "aws_ecs_service" "egress" {
  name            = "egress" # SERVER_EGRESS_SERVICE
  cluster         = aws_ecs_cluster.jobs.id
  task_definition = aws_ecs_task_definition.egress.arn
  desired_count   = 1
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = var.network.public_subnet_ids
    security_groups  = [local.groups["egress"]]
    assign_public_ip = true
  }
  depends_on = [aws_iam_role_policy.start, aws_vpc_endpoint.registry]
}

# --- the worker -------------------------------------------------------------------------------------
locals {
  # A key that the secret doesn't have stops the task from starting: asked for only when needed
  worker_secrets = concat(["SERVER_DATABASE_URL"], var.llm_provider == "anthropic" ? ["SERVER_ANTHROPIC_API_KEY"] : [], var.github_app_id != null ? ["SERVER_GITHUB_PRIVATE_KEY"] : [])
  worker_env = merge(var.env, {
    SERVER_LLM_PROVIDER          = var.llm_provider
    SERVER_CHAT_MODEL            = var.chat_model
    SERVER_BEDROCK_REGION        = local.region
    SERVER_EMBEDDING_MODEL       = "bedrock:${var.embedding_model}"
    SERVER_RUNNER_CLUSTER        = aws_ecs_cluster.jobs.name
    SERVER_RUNNER_TASK           = aws_ecs_task_definition.runner.arn
    SERVER_RUNNER_SUBNETS        = join(",", var.network.job_subnet_ids)
    SERVER_RUNNER_SECURITY_GROUP = local.groups["runner"]
    SERVER_EGRESS_SERVICE        = "egress"
    # customers' Jira, GitHub and Chroma: through the second container, which refuses private
    # addresses, as in compose.yaml
    HTTPS_PROXY = "http://127.0.0.1:3128"
    HTTP_PROXY  = "http://127.0.0.1:3128"
    NO_PROXY    = "localhost,127.0.0.1,169.254.170.2,${var.env.SERVER_CHROMA_HOST}"
  }, var.github_app_id == null ? {} : { SERVER_GITHUB_APP_ID = var.github_app_id })
}

resource "aws_ecs_task_definition" "worker" {
  family                   = "${var.name}-worker"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 2048
  execution_role_arn       = aws_iam_role.start["worker"].arn
  task_role_arn            = aws_iam_role.worker.arn

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }
  volume { name = "tmp" }
  volume { name = "sandbox" }

  container_definitions = jsonencode([
    merge(local.hardened, {
      name             = "worker"
      image            = var.images.server
      command          = ["python", "-m", "agentic_qa_server.worker.main"]
      mountPoints      = local.writable
      environment      = [for k, v in local.worker_env : { name = k, value = v }]
      secrets          = [for k in local.worker_secrets : { name = k, valueFrom = "${var.secret_arn}:${k}::" }]
      dependsOn        = [{ containerName = "way-out", condition = "START" }]
      stopTimeout      = 30 # a run goes on from its last checkpoint
      logConfiguration = local.logs.worker
    }),
    merge(local.hardened, {
      name             = "way-out"
      image            = var.images.server
      command          = ["python", "-m", "agentic_qa_server.isolation.egress"]
      environment      = [{ name = "EGRESS_ALLOW", value = "*" }]
      logConfiguration = local.logs.worker
    }),
  ])
}

resource "aws_ecs_service" "worker" {
  name            = "worker"
  cluster         = aws_ecs_cluster.jobs.id
  task_definition = aws_ecs_task_definition.worker.arn
  desired_count   = 1
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = var.network.public_subnet_ids
    security_groups  = [local.groups["worker"]]
    assign_public_ip = true
  }
  depends_on = [aws_iam_role_policy.start, aws_iam_role_policy.worker, aws_vpc_endpoint.registry]
}
