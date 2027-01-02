# Two kinds of role. "start": what Fargate needs to start a task (image, logs, its secrets).
# "api": what the API itself may do. The setup task calls no AWS service, so it has none.

locals {
  trust = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Condition = { StringEquals = { "aws:SourceAccount" = data.aws_caller_identity.current.account_id } }
    }]
  })
  # which secrets each task may be started with
  start = {
    web   = { secrets = [local.base.secret_arns.api], logs = ["api", "web"] }
    setup = { secrets = [local.base.secret_arns.api, local.base.secret_arns.worker, local.base.database.admin_secret_arn], logs = ["setup"] }
  }
  files = "arn:aws:s3:::${local.base.app_env.SERVER_BUCKET}/orgs/*"
  queues = [
    for name in [local.base.app_env.SERVER_RUNS_QUEUE, local.base.app_env.SERVER_INGEST_QUEUE] :
    "arn:aws:sqs:${var.region}:${data.aws_caller_identity.current.account_id}:${name}"
  ]
}

resource "aws_iam_role" "start" {
  for_each = local.start

  name               = "${local.name}-start-${each.key}"
  assume_role_policy = local.trust
}

resource "aws_iam_role_policy" "start" {
  for_each = local.start

  name = "start"
  role = aws_iam_role.start[each.key].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ecr:GetAuthorizationToken", Resource = "*" },
      {
        Effect   = "Allow"
        Action   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = "arn:aws:ecr:${var.region}:${data.aws_caller_identity.current.account_id}:repository/agentic-qa-*"
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = [for name in each.value.logs : "${aws_cloudwatch_log_group.this[name].arn}:*"]
      },
      { Effect = "Allow", Action = "secretsmanager:GetSecretValue", Resource = each.value.secrets },
      {
        Effect    = "Allow"
        Action    = "kms:Decrypt"
        Resource  = local.base.kms_key_arn
        Condition = { StringEquals = { "kms:ViaService" = "secretsmanager.${var.region}.amazonaws.com" } }
      },
    ]
  })
}

resource "aws_iam_role" "api" {
  name               = "${local.name}-api"
  assume_role_policy = local.trust
}

resource "aws_iam_role_policy" "api" {
  name = "api"
  role = aws_iam_role.api.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Sid = "Files", Effect = "Allow", Action = ["s3:GetObject", "s3:PutObject"], Resource = local.files },
      { Sid = "Work", Effect = "Allow", Action = ["sqs:GetQueueUrl", "sqs:SendMessage"], Resource = local.queues },
      { Sid = "SaveSecrets", Effect = "Allow", Action = "kms:Encrypt", Resource = local.base.kms_key_arn },
      {
        # the key of the files, only through S3: the API can't read a customer's secret back
        Sid       = "FilesKey"
        Effect    = "Allow"
        Action    = ["kms:Decrypt", "kms:GenerateDataKey"]
        Resource  = local.base.kms_key_arn
        Condition = { StringEquals = { "kms:ViaService" = "s3.${var.region}.amazonaws.com" } }
      },
    ]
  })
}
