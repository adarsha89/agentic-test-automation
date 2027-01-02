# "start": what Fargate needs to start a task. "worker": what the worker itself may do.

locals {
  trust = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Condition = { StringEquals = { "aws:SourceAccount" = local.account } }
    }]
  })
  pull = [
    { Effect = "Allow", Action = ["ecr:GetAuthorizationToken"], Resource = ["*"] },
    {
      Effect   = "Allow"
      Action   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
      Resource = ["arn:aws:ecr:${local.region}:${local.account}:repository/agentic-qa-*"]
    },
  ]
  write_logs = {
    for name, group in aws_cloudwatch_log_group.this : name => {
      Effect   = "Allow"
      Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
      Resource = ["${group.arn}:*"]
    }
  }
  read_secret = [
    { Effect = "Allow", Action = ["secretsmanager:GetSecretValue"], Resource = [var.secret_arn] },
    {
      Effect    = "Allow"
      Action    = ["kms:Decrypt"]
      Resource  = [var.kms_key_arn]
      Condition = { StringEquals = { "kms:ViaService" = "secretsmanager.${local.region}.amazonaws.com" } }
    },
  ]
  start = {
    runner = jsonencode({ Version = "2012-10-17", Statement = local.pull })
    egress = jsonencode({ Version = "2012-10-17", Statement = concat(local.pull, [local.write_logs["egress"]]) })
    worker = jsonencode({ Version = "2012-10-17", Statement = concat(local.pull, [local.write_logs["worker"]], local.read_secret) })
  }
  bucket  = "arn:aws:s3:::${var.env.SERVER_BUCKET}"
  cluster = { ArnEquals = { "ecs:cluster" = aws_ecs_cluster.jobs.arn } }
}

resource "aws_iam_role" "start" {
  for_each = toset(["runner", "egress", "worker"])

  name               = "${var.name}-start-${each.key}"
  assume_role_policy = local.trust
}

resource "aws_iam_role_policy" "start" {
  for_each = toset(["runner", "egress", "worker"])

  name   = "start"
  role   = aws_iam_role.start[each.key].id
  policy = local.start[each.key]
}

resource "aws_iam_role" "worker" {
  name               = "${var.name}-worker"
  assume_role_policy = local.trust
}

resource "aws_iam_role_policy" "worker" {
  name = "worker"
  role = aws_iam_role.worker.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Sid = "Files", Effect = "Allow", Action = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"], Resource = "${local.bucket}/orgs/*" },
      { Sid = "ListFiles", Effect = "Allow", Action = "s3:ListBucket", Resource = local.bucket, Condition = { StringLike = { "s3:prefix" = "orgs/*" } } },
      {
        Sid    = "Work"
        Effect = "Allow"
        Action = ["sqs:GetQueueUrl", "sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:ChangeMessageVisibility"]
        Resource = [
          for name in [var.env.SERVER_RUNS_QUEUE, var.env.SERVER_INGEST_QUEUE] : "arn:aws:sqs:${local.region}:${local.account}:${name}"
        ]
      },
      # customers' saved secrets, and the files' key
      { Sid = "Secrets", Effect = "Allow", Action = ["kms:Decrypt", "kms:GenerateDataKey"], Resource = var.kms_key_arn },
      {
        Sid    = "Models"
        Effect = "Allow"
        Action = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
        Resource = concat(
          ["arn:aws:bedrock:${local.region}::foundation-model/${var.embedding_model}"], # with either provider
          var.llm_provider == "bedrock" ? [
            "arn:aws:bedrock:${local.region}:${local.account}:inference-profile/${var.chat_model}",
            # the profile's two regions in India
            "arn:aws:bedrock:ap-south-1::foundation-model/${trimprefix(var.chat_model, "in.")}",
            "arn:aws:bedrock:ap-south-2::foundation-model/${trimprefix(var.chat_model, "in.")}",
          ] : []
        )
      },
      { Sid = "StartJobs", Effect = "Allow", Action = "ecs:RunTask", Resource = "${aws_ecs_task_definition.runner.arn_without_revision}:*", Condition = local.cluster },
      { Sid = "FollowJobs", Effect = "Allow", Action = ["ecs:DescribeTasks", "ecs:StopTask", "ecs:ListTasks"], Resource = "*", Condition = local.cluster },
      {
        # only the role that downloads the image: a job can't be given more
        Sid       = "JobRole"
        Effect    = "Allow"
        Action    = "iam:PassRole"
        Resource  = aws_iam_role.start["runner"].arn
        Condition = { StringEquals = { "iam:PassedToService" = "ecs-tasks.amazonaws.com" } }
      },
    ]
  })
}
