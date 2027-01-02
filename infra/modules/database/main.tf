# PostgreSQL. Stopped while the app is not in use (down.sh), never destroyed.

resource "aws_db_subnet_group" "this" {
  name       = var.name
  subnet_ids = var.subnet_ids
}

resource "aws_db_parameter_group" "this" {
  name   = var.name
  family = "postgres18"

  parameter {
    name         = "rds.force_ssl" # encrypted connections only
    value        = "1"
    apply_method = "pending-reboot" # as AWS reports its own default: else every plan shows a change
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_db_instance" "this" {
  identifier = var.name

  engine                     = "postgres"
  engine_version             = "18" # RDS adds the small updates by itself
  auto_minor_version_upgrade = true
  instance_class             = "db.t4g.micro"
  multi_az                   = false

  storage_type          = "gp3"
  allocated_storage     = 20
  max_allocated_storage = 50
  storage_encrypted     = true
  kms_key_id            = var.kms_key_arn

  # Only for making the three roles and the database (as deploy/local/postgres-init.sh).
  # RDS makes this password, keeps it in Secrets Manager and changes it; it is never in the state.
  username                      = "postgres"
  manage_master_user_password   = true
  master_user_secret_kms_key_id = var.kms_key_arn

  db_subnet_group_name   = aws_db_subnet_group.this.name
  parameter_group_name   = aws_db_parameter_group.this.name
  vpc_security_group_ids = [var.security_group_id]
  publicly_accessible    = false

  backup_retention_period   = var.backup_days
  backup_window             = "20:00-20:30" # 01:30 in India
  maintenance_window        = "sat:21:00-sat:21:30"
  copy_tags_to_snapshot     = true
  deletion_protection       = true
  skip_final_snapshot       = false
  final_snapshot_identifier = "${var.name}-final"
  apply_immediately         = true

  lifecycle {
    prevent_destroy = true
  }
}

# --- AWS starts a stopped database after 7 days. This stops it again. -------------------------
data "archive_file" "keep_stopped" {
  type        = "zip"
  source_file = "${path.module}/lambda/keep_stopped.py"
  output_path = "${path.module}/.build/keep_stopped.zip"
}

resource "aws_cloudwatch_log_group" "keep_stopped" {
  name              = "/aws/lambda/${var.name}-keep-stopped"
  retention_in_days = 30
}

resource "aws_iam_role" "keep_stopped" {
  name = "${var.name}-keep-stopped"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "keep_stopped" {
  name = "stop-this-database"
  role = aws_iam_role.keep_stopped.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "rds:StopDBInstance", "rds:ListTagsForResource", "rds:AddTagsToResource",
          "rds:RemoveTagsFromResource",
        ]
        Resource = aws_db_instance.this.arn
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.keep_stopped.arn}:*"
      },
    ]
  })
}

resource "aws_lambda_function" "keep_stopped" {
  function_name    = "${var.name}-keep-stopped"
  role             = aws_iam_role.keep_stopped.arn
  runtime          = "python3.13"
  architectures    = ["arm64"]
  handler          = "keep_stopped.handler"
  filename         = data.archive_file.keep_stopped.output_path
  source_code_hash = data.archive_file.keep_stopped.output_base64sha256
  timeout          = 30
  depends_on       = [aws_cloudwatch_log_group.keep_stopped]
}

resource "aws_cloudwatch_event_rule" "started" {
  name        = "${var.name}-database-started"
  description = "The database was started, by AWS (0154) or is now up (0088)"
  event_pattern = jsonencode({
    source      = ["aws.rds"]
    detail-type = ["RDS DB Instance Event"]
    resources   = [aws_db_instance.this.arn]
    detail      = { EventID = ["RDS-EVENT-0154", "RDS-EVENT-0088"] }
  })
}

resource "aws_cloudwatch_event_target" "keep_stopped" {
  rule = aws_cloudwatch_event_rule.started.name
  arn  = aws_lambda_function.keep_stopped.arn
}

resource "aws_lambda_permission" "events" {
  statement_id  = "events"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.keep_stopped.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.started.arn
}
