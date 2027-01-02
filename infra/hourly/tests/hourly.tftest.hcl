mock_provider "aws" {
  mock_data "aws_caller_identity" {
    defaults = { account_id = "111122223333" }
  }
  mock_data "aws_region" {
    defaults = { region = "ap-south-1" }
  }
  mock_resource "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::111122223333:role/mock" }
  }
  mock_resource "aws_acm_certificate" {
    defaults = { arn = "arn:aws:acm:ap-south-1:111122223333:certificate/mock" }
  }
  mock_resource "aws_lb" {
    defaults = { arn = "arn:aws:elasticloadbalancing:ap-south-1:111122223333:loadbalancer/app/mock/1" }
  }
  mock_resource "aws_lb_target_group" {
    defaults = { arn = "arn:aws:elasticloadbalancing:ap-south-1:111122223333:targetgroup/mock/1" }
  }
  mock_resource "aws_ecs_task_definition" {
    defaults = { arn = "arn:aws:ecs:ap-south-1:111122223333:task-definition/mock:1" }
  }
}

override_data {
  target = data.terraform_remote_state.base
  values = {
    outputs = {
      domain      = { name = "app.example.test", zone_id = "Z1" }
      csp_connect = "https://login.test"
      kms_key_arn = "arn:aws:kms:ap-south-1:111122223333:key/k"
      secret_arns = {
        api    = "arn:aws:secretsmanager:ap-south-1:111122223333:secret:api"
        worker = "arn:aws:secretsmanager:ap-south-1:111122223333:secret:worker"
      }
      database   = { address = "db.test", identifier = "db", admin_secret_arn = "arn:aws:secretsmanager:ap-south-1:111122223333:secret:admin" }
      web_config = { issuer = "https://i.test", client_id = "c", sign_up_url = "https://login.test/signup", sign_out_url = "https://login.test/logout" }
      app_env    = { SERVER_BUCKET = "files", SERVER_RUNS_QUEUE = "runs", SERVER_INGEST_QUEUE = "ingest", SERVER_CHROMA_HOST = "10.40.128.10" }
      network = {
        vpc_id             = "vpc-1"
        public_subnet_ids  = ["subnet-1", "subnet-2"]
        job_subnet_ids     = ["subnet-jobs-1", "subnet-jobs-2"]
        security_group_ids = { api = "sg-api", worker = "sg-worker", runner = "sg-runner", egress = "sg-egress", registry = "sg-registry" }
      }
    }
  }
}

variables {
  image_tag = "20270102-120000"
}

run "the_website" {
  command = apply

  assert {
    condition     = aws_vpc_security_group_ingress_rule.web_from_door.referenced_security_group_id == aws_security_group.door.id
    error_message = "The task has a public address: only the load balancer may reach it."
  }
  assert {
    condition     = aws_lb_listener.http.default_action[0].type == "redirect"
    error_message = "Nothing is served without HTTPS."
  }
  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.web.container_definitions)[0].environment : "${e.name}=${e.value}"], "SERVER_WORKER_AVAILABLE=false")
    error_message = "No worker runs here, so the API must say so."
  }
}

run "off_unless_asked" {
  command = apply

  assert {
    condition     = length(module.worker) == 0
    error_message = "The website alone must not start, or pay for, the worker."
  }
}

run "test_runs" {
  command = apply
  variables {
    worker = true
  }

  assert {
    condition     = contains([for e in jsondecode(aws_ecs_task_definition.web.container_definitions)[0].environment : "${e.name}=${e.value}"], "SERVER_WORKER_AVAILABLE=true")
    error_message = "The API must accept runs now."
  }
  assert {
    condition = module.worker[0].worker_env.SERVER_EXPLORE_SUBGRAPH == "true" && contains(
      [for e in jsondecode(aws_ecs_task_definition.web.container_definitions)[0].environment : "${e.name}=${e.value}"], "SERVER_EXPLORE_SUBGRAPH=true"
    )
    error_message = "Worker and API must agree on how test cases are explored."
  }
  assert {
    condition     = module.worker[0].runner.task_role == null && length(module.worker[0].runner.settings) == 0
    error_message = "Hostile code runs there: no AWS role, no setting, no secret."
  }
  assert {
    condition     = module.worker[0].worker_env.SERVER_RUNNER_SUBNETS == "subnet-jobs-1,subnet-jobs-2" && module.worker[0].worker_env.SERVER_RUNNER_SECURITY_GROUP == "sg-runner"
    error_message = "Jobs must run in the subnets without a route to the internet."
  }
  assert {
    condition     = !strcontains(module.worker[0].policy, "secret:api") && !strcontains(module.worker[0].policy, "sqs:SendMessage")
    error_message = "The worker needs neither."
  }
  assert {
    condition     = module.worker[0].worker_env.SERVER_LLM_PROVIDER == "bedrock" && module.worker[0].worker_env.SERVER_CHAT_MODEL == "in.anthropic.claude-sonnet-5-6"
    error_message = "Unless asked otherwise, prompts stay in India."
  }
  assert {
    condition     = !contains(module.worker[0].worker_secrets, "SERVER_ANTHROPIC_API_KEY") && strcontains(module.worker[0].policy, "inference-profile/in.anthropic.claude-sonnet-5-6")
    error_message = "Bedrock signs in with the worker's role. A key the secret doesn't have would stop the task."
  }
}

run "test_runs_with_an_anthropic_key" {
  command = apply
  variables {
    worker       = true
    llm_provider = "anthropic"
  }

  assert {
    condition     = module.worker[0].worker_env.SERVER_LLM_PROVIDER == "anthropic" && module.worker[0].worker_env.SERVER_CHAT_MODEL == "claude-sonnet-4-6"
    error_message = "Anthropic's API has its own model ids, without in.anthropic."
  }
  assert {
    condition     = contains(module.worker[0].worker_secrets, "SERVER_ANTHROPIC_API_KEY") && !contains(keys(module.worker[0].worker_env), "SERVER_ANTHROPIC_API_KEY")
    error_message = "The key comes from the secret, never as a plain setting."
  }
  assert {
    condition     = !strcontains(aws_ecs_task_definition.web.container_definitions, "SERVER_ANTHROPIC_API_KEY") && length(module.worker[0].runner.settings) == 0
    error_message = "Only the worker gets the key."
  }
  assert {
    condition     = module.worker[0].worker_env.SERVER_PRICE_CACHE_READ_PER_MTOK == "0.3" && strcontains(aws_ecs_task_definition.web.container_definitions, "SERVER_PRICE_CACHE_READ_PER_MTOK")
    error_message = "The report (worker) and the run page (API) both show what a run costs."
  }
  assert {
    condition     = !strcontains(module.worker[0].policy, "inference-profile") && strcontains(module.worker[0].policy, "titan-embed")
    error_message = "No chat model of Bedrock is used, only its embeddings."
  }
}

run "no_github_app" {
  command = apply
  variables {
    worker     = true
    github_app = null # whatever github.auto.tfvars says
  }

  assert {
    condition     = !strcontains(aws_ecs_task_definition.web.container_definitions, "GITHUB") && !contains(module.worker[0].worker_secrets, "SERVER_GITHUB_PRIVATE_KEY")
    error_message = "A key the secret doesn't have would stop the tasks."
  }
}

run "github_app" {
  command = apply
  variables {
    worker     = true
    github_app = { id = "123", slug = "app", client_id = "Iv1" }
  }

  assert {
    condition = alltrue([for k in ["SERVER_GITHUB_CLIENT_SECRET", "SERVER_GITHUB_PRIVATE_KEY"] :
      contains([for s in jsondecode(aws_ecs_task_definition.web.container_definitions)[0].secrets : s.name], k) &&
      !contains([for e in jsondecode(aws_ecs_task_definition.web.container_definitions)[0].environment : e.name], k)
    ])
    error_message = "Both come from the secret, never as plain settings."
  }
  assert {
    condition     = module.worker[0].worker_env.SERVER_GITHUB_APP_ID == "123" && contains(module.worker[0].worker_secrets, "SERVER_GITHUB_PRIVATE_KEY") && !contains(module.worker[0].worker_secrets, "SERVER_GITHUB_CLIENT_SECRET")
    error_message = "The worker makes tokens for one repository; it signs nobody in."
  }
  assert {
    condition     = length(module.worker[0].runner.settings) == 0
    error_message = "Customer code never gets any of it."
  }
}

run "no_other_provider" {
  command = plan
  variables {
    llm_provider = "ollama"
  }
  expect_failures = [var.llm_provider]
}

run "who_may_read_what" {
  command = apply

  assert {
    condition     = !strcontains(aws_iam_role_policy.start["web"].policy, "secret:admin") && !strcontains(aws_iam_role_policy.start["web"].policy, "secret:worker")
    error_message = "The website's task must not get the database's admin or the worker's secrets."
  }
  assert {
    condition = alltrue([
      for s in jsondecode(aws_iam_role_policy.api.policy).Statement :
      !contains(flatten([s.Action]), "kms:Decrypt") || s.Condition.StringEquals["kms:ViaService"] == "s3.ap-south-1.amazonaws.com"
    ])
    error_message = "The API must not be able to read a customer's saved secret."
  }
}
