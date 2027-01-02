# What costs by the hour and holds no data: made by infra/up.sh, destroyed by infra/down.sh.
# The website: sign-in, accounts, organisations, settings. With -var worker=true also the worker
# and what runs its tests (modules/worker). Nothing needs a NAT gateway.
#
#   browser --443--> load balancer --8080--> one Fargate task: nginx (web app) --> API
#
# Until CloudFront is allowed, the load balancer serves the web app too, on the app's own name.
terraform {
  backend "s3" {
    key          = "agentic-qa/hourly/terraform.tfstate"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "agentic-qa"
      env        = "staging"
      managed_by = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

data "terraform_remote_state" "base" {
  backend = "s3"
  config = {
    bucket = "agentic-qa-tfstate-${data.aws_caller_identity.current.account_id}"
    key    = "agentic-qa/base/terraform.tfstate"
    region = var.region
  }
}

locals {
  name = "agentic-qa-staging"
  base = data.terraform_remote_state.base.outputs
  chat_model = {
    bedrock = "in.anthropic.claude-sonnet-5-6" # processed in Mumbai or Hyderabad: prompts stay in India
    # Anthropic's own API: prompts leave India. claude-sonnet-5-6 needs images built after
    # 2027-01-02 (llm.py: ThinkingClaude); older ones get a 400. Change the prices with it
    anthropic = "claude-sonnet-4-6"
  }[var.llm_provider]
  # USD per million tokens, for the cost on the run page. Bedrock has its own prices: not set, so 0
  prices = {
    bedrock = {}
    anthropic = {
      SERVER_PRICE_INPUT_PER_MTOK       = "3"
      SERVER_PRICE_OUTPUT_PER_MTOK      = "15"
      SERVER_PRICE_CACHE_READ_PER_MTOK  = "0.3"
      SERVER_PRICE_CACHE_WRITE_PER_MTOK = "3.75"
    }
  }[var.llm_provider]
  registry = "${data.aws_caller_identity.current.account_id}.dkr.ecr.${var.region}.amazonaws.com"
  image    = { for name in ["server", "web"] : name => "${local.registry}/agentic-qa-${name}:${var.image_tag}" }
}

# --- the public door ---------------------------------------------------------------------------
resource "aws_security_group" "door" {
  name        = "${local.name}-door"
  description = "Load balancer"
  vpc_id      = local.base.network.vpc_id
}

resource "aws_vpc_security_group_ingress_rule" "door" {
  for_each = toset(["80", "443"])

  security_group_id = aws_security_group.door.id
  description       = "The website is public (80 only redirects)"
  ip_protocol       = "tcp"
  from_port         = tonumber(each.key)
  to_port           = tonumber(each.key)
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "door_to_web" {
  security_group_id            = aws_security_group.door.id
  referenced_security_group_id = local.base.network.security_group_ids.api
  description                  = "To the web app"
  ip_protocol                  = "tcp"
  from_port                    = 8080
  to_port                      = 8080
}

# The task has a public address, to reach AWS without a NAT gateway; only the door gets in.
resource "aws_vpc_security_group_ingress_rule" "web_from_door" {
  security_group_id            = local.base.network.security_group_ids.api
  referenced_security_group_id = aws_security_group.door.id
  description                  = "From the load balancer"
  ip_protocol                  = "tcp"
  from_port                    = 8080
  to_port                      = 8080
}

# CloudFront's certificate is in us-east-1 and can't be used here. The DNS record that proves the
# name is the same for both, and modules/dns has made it: this one is issued at once.
resource "aws_acm_certificate" "app" {
  domain_name       = local.base.domain.name
  validation_method = "DNS"

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_acm_certificate_validation" "app" {
  certificate_arn = aws_acm_certificate.app.arn

  timeouts {
    create = "15m"
  }
}

resource "aws_lb" "this" {
  name                       = local.name
  load_balancer_type         = "application"
  security_groups            = [aws_security_group.door.id]
  subnets                    = local.base.network.public_subnet_ids
  drop_invalid_header_fields = true
  idle_timeout               = 3700 # live events of a run, as proxy_read_timeout in nginx
}

resource "aws_lb_target_group" "web" {
  name                 = "${local.name}-web"
  port                 = 8080
  protocol             = "HTTP"
  target_type          = "ip"
  vpc_id               = local.base.network.vpc_id
  deregistration_delay = 15

  health_check {
    path                = "/api/health" # through nginx: both containers work
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "https" {
  load_balancer_arn = aws_lb.this.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = aws_acm_certificate_validation.app.certificate_arn

  routing_http_response_strict_transport_security_header_value = "max-age=31536000"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.web.arn
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.this.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type = "redirect"
    redirect {
      port        = "443"
      protocol    = "HTTPS"
      status_code = "HTTP_301"
    }
  }
}

resource "aws_route53_record" "app" {
  zone_id = local.base.domain.zone_id
  name    = local.base.domain.name
  type    = "A"
  alias {
    name                   = aws_lb.this.dns_name
    zone_id                = aws_lb.this.zone_id
    evaluate_target_health = false
  }
}

# --- the containers ----------------------------------------------------------------------------
resource "aws_ecs_cluster" "this" {
  name = local.name
}

resource "aws_cloudwatch_log_group" "this" {
  for_each = toset(["api", "web", "setup"])

  name              = "/${local.name}/${each.key}"
  retention_in_days = 30
}

locals {
  logs = {
    for name, group in aws_cloudwatch_log_group.this : name => {
      logDriver = "awslogs"
      options = {
        awslogs-group         = group.name
        awslogs-region        = var.region
        awslogs-stream-prefix = name
      }
    }
  }
  # Explore each test case first, then write without the browser: a writer with the browser ran
  # out of turns before it answered (2027-01-02). The API says with it that the app map is used.
  app_env = merge(local.base.app_env, local.prices, { SERVER_EXPLORE_SUBGRAPH = "true" })
  api_env = merge(local.app_env, {
    SERVER_LLM_PROVIDER     = var.llm_provider
    SERVER_CHAT_MODEL       = local.chat_model
    SERVER_WORKER_AVAILABLE = tostring(var.worker)
    }, var.github_app == null ? {} : {
    SERVER_GITHUB_APP_ID    = var.github_app.id
    SERVER_GITHUB_APP_SLUG  = var.github_app.slug
    SERVER_GITHUB_CLIENT_ID = var.github_app.client_id
  })
  # A key that the secret doesn't have stops the task from starting: asked for only when needed
  api_secrets = concat(
    ["SERVER_DATABASE_URL", "SERVER_STATE_SECRET"],
    var.github_app == null ? [] : ["SERVER_GITHUB_CLIENT_SECRET", "SERVER_GITHUB_PRIVATE_KEY"],
  )
  web_env = {
    WEB_API               = "127.0.0.1:8000"
    WEB_ISSUER            = local.base.web_config.issuer
    WEB_CLIENT_ID         = local.base.web_config.client_id
    WEB_SIGN_UP_URL       = local.base.web_config.sign_up_url
    WEB_SIGN_OUT_URL      = local.base.web_config.sign_out_url
    CSP_CONNECT           = local.base.csp_connect
    NGINX_ENVSUBST_FILTER = "^(CSP|WEB)_"
  }
}

resource "aws_ecs_task_definition" "web" {
  family                   = "${local.name}-web"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.start["web"].arn
  task_role_arn            = aws_iam_role.api.arn

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }

  container_definitions = jsonencode([
    {
      name                   = "api"
      image                  = local.image.server
      essential              = true
      command                = ["uvicorn", "agentic_qa_server.api.app:create_app", "--factory", "--host", "127.0.0.1", "--port", "8000", "--no-access-log"]
      readonlyRootFilesystem = true
      linuxParameters        = { capabilities = { add = [], drop = ["ALL"] } } # add: else a change in every plan
      environment            = [for k, v in local.api_env : { name = k, value = v }]
      secrets = [for k in local.api_secrets :
        { name = k, valueFrom = "${local.base.secret_arns.api}:${k}::" }
      ]
      healthCheck = {
        command     = ["CMD", "python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"]
        interval    = 10
        retries     = 5
        timeout     = 5
        startPeriod = 60
      }
      logConfiguration = local.logs.api
    },
    {
      name             = "web"
      image            = local.image.web
      essential        = true
      environment      = [for k, v in local.web_env : { name = k, value = v }]
      portMappings     = [{ containerPort = 8080, hostPort = 8080, protocol = "tcp" }]
      dependsOn        = [{ containerName = "api", condition = "HEALTHY" }]
      logConfiguration = local.logs.web
    },
  ])
}

resource "aws_ecs_service" "web" {
  name            = "web"
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.web.arn
  desired_count   = 1
  launch_type     = "FARGATE"

  wait_for_steady_state = true
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = local.base.network.public_subnet_ids
    security_groups  = [local.base.network.security_group_ids.api]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.web.arn
    container_name   = "web"
    container_port   = 8080
  }

  timeouts {
    create = "15m"
  }
  depends_on = [aws_lb_listener.https, aws_iam_role_policy.start, aws_iam_role_policy.api]
}

# Started by up.sh and accounts.sh, never by itself: roles, database, migrations, accounts.
resource "aws_ecs_task_definition" "setup" {
  family                   = "${local.name}-setup"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.start["setup"].arn

  runtime_platform {
    cpu_architecture        = "ARM64"
    operating_system_family = "LINUX"
  }

  container_definitions = jsonencode([{
    name                   = "setup"
    image                  = local.image.server
    essential              = true
    entryPoint             = ["python", "-m", "agentic_qa_server.db.setup"]
    readonlyRootFilesystem = true
    linuxParameters        = { capabilities = { add = [], drop = ["ALL"] } } # add: else a change in every plan
    secrets = [
      { name = "ADMIN_USERNAME", valueFrom = "${local.base.database.admin_secret_arn}:username::" },
      { name = "ADMIN_PASSWORD", valueFrom = "${local.base.database.admin_secret_arn}:password::" },
      { name = "API_DATABASE_URL", valueFrom = "${local.base.secret_arns.api}:SERVER_DATABASE_URL::" },
      { name = "WORKER_DATABASE_URL", valueFrom = "${local.base.secret_arns.worker}:SERVER_DATABASE_URL::" },
    ]
    logConfiguration = local.logs.setup
  }])
}

# --- test runs --------------------------------------------------------------------------------
module "worker" {
  source = "../modules/worker"
  count  = var.worker ? 1 : 0

  name    = local.name
  network = local.base.network
  images = {
    server = local.image.server
    runner = "${local.registry}/agentic-qa-runner:${var.image_tag}"
  }
  env          = local.app_env
  secret_arn   = local.base.secret_arns.worker
  kms_key_arn  = local.base.kms_key_arn
  llm_provider = var.llm_provider
  chat_model   = local.chat_model

  github_app_id = try(var.github_app.id, null)
}
