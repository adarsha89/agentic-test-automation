# The network. Everything here is free and stays; what costs by the hour (NAT gateway, load
# balancer) comes and goes with the hourly stack.
#
#   public subnets    load balancer, NAT gateway
#   private subnets   database, Chroma: no public address, no way in from outside
#   job subnets       containers that run generated and customers' code: no route to the internet,
#                     ever. Their one way out is the egress proxy, which knows each job's origins

data "aws_region" "current" {}

data "aws_availability_zones" "available" {
  state = "available"
}

locals {
  zones = slice(data.aws_availability_zones.available.names, 0, 2) # two: RDS and the ALB ask for it
}

resource "aws_vpc" "this" {
  cidr_block           = var.cidr_block
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = var.name }
}

# What is started without its own group gets no network at all.
resource "aws_default_security_group" "this" {
  vpc_id = aws_vpc.this.id
}

resource "aws_internet_gateway" "this" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = var.name }
}

resource "aws_subnet" "public" {
  count = 2

  vpc_id                  = aws_vpc.this.id
  availability_zone       = local.zones[count.index]
  cidr_block              = cidrsubnet(var.cidr_block, 4, count.index)
  map_public_ip_on_launch = false
  tags                    = { Name = "${var.name}-public-${count.index}" }
}

resource "aws_subnet" "private" {
  count = 2

  vpc_id            = aws_vpc.this.id
  availability_zone = local.zones[count.index]
  cidr_block        = cidrsubnet(var.cidr_block, 4, 8 + count.index)
  tags              = { Name = "${var.name}-private-${count.index}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = "${var.name}-public" }
}

resource "aws_route" "internet" {
  route_table_id         = aws_route_table.public.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = aws_internet_gateway.this.id
}

resource "aws_route_table_association" "public" {
  count = 2

  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

# No way out until the hourly stack adds its NAT gateway to this table.
resource "aws_route_table" "private" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = "${var.name}-private" }
}

resource "aws_route_table_association" "private" {
  count = 2

  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

# Free, and S3 traffic then does not pay for the NAT gateway. Amazon Linux's packages are in S3.
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.this.id
  service_name      = "com.amazonaws.${data.aws_region.current.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.private.id]
  tags              = { Name = "${var.name}-s3" }
}

# --- the jobs ----------------------------------------------------------------------------------
resource "aws_subnet" "jobs" {
  count = 2

  vpc_id            = aws_vpc.this.id
  availability_zone = local.zones[count.index]
  cidr_block        = cidrsubnet(var.cidr_block, 4, 12 + count.index)
  tags              = { Name = "${var.name}-jobs-${count.index}" }
}

resource "aws_route_table" "jobs" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = "${var.name}-jobs" }
}

resource "aws_route_table_association" "jobs" {
  count = 2

  subnet_id      = aws_subnet.jobs[count.index].id
  route_table_id = aws_route_table.jobs.id
}

# Only to download the runner's image. Not to anyone's bucket: data could leave that way.
resource "aws_vpc_endpoint" "jobs_s3" {
  vpc_id            = aws_vpc.this.id
  service_name      = "com.amazonaws.${data.aws_region.current.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.jobs.id]
  tags              = { Name = "${var.name}-jobs-s3" }

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = "*"
      Action    = "s3:GetObject"
      Resource  = "arn:aws:s3:::prod-${data.aws_region.current.region}-starport-layer-bucket/*"
    }]
  })
}

# --- who may talk to whom --------------------------------------------------------------------
resource "aws_security_group" "this" {
  for_each = {
    api      = "API"
    worker   = "Worker (runs the agents)"
    database = "PostgreSQL: only from the API and the worker"
    chroma   = "Chroma: only from the worker"
    runner   = "Jobs: generated and customer code"
    egress   = "Egress proxy of the jobs"
    registry = "Private addresses of the image registry"
  }

  name        = "${var.name}-${each.key}"
  description = each.value
  vpc_id      = aws_vpc.this.id
  tags        = { Name = "${var.name}-${each.key}" }
}

locals {
  allowed = {
    api_database    = { from = "api", to = "database", port = 5432 }
    worker_database = { from = "worker", to = "database", port = 5432 }
    worker_chroma   = { from = "worker", to = "chroma", port = 8000 } # Chroma has no password
    worker_runner   = { from = "worker", to = "runner", port = 8090 } # isolation/serve.py
    worker_browser  = { from = "worker", to = "runner", port = 8931 } # Playwright MCP
    worker_egress   = { from = "worker", to = "egress", port = 3129 } # sets a job's rules
    runner_egress   = { from = "runner", to = "egress", port = 3128 }
    runner_registry = { from = "runner", to = "registry", port = 443 }
    egress_registry = { from = "egress", to = "registry", port = 443 }
    worker_registry = { from = "worker", to = "registry", port = 443 }
    api_registry    = { from = "api", to = "registry", port = 443 }
  }
}

resource "aws_vpc_security_group_egress_rule" "inside" {
  for_each = local.allowed

  security_group_id            = aws_security_group.this[each.value.from].id
  referenced_security_group_id = aws_security_group.this[each.value.to].id
  description                  = "To ${each.value.to}"
  ip_protocol                  = "tcp"
  from_port                    = each.value.port
  to_port                      = each.value.port
}

resource "aws_vpc_security_group_ingress_rule" "inside" {
  for_each = local.allowed

  security_group_id            = aws_security_group.this[each.value.to].id
  referenced_security_group_id = aws_security_group.this[each.value.from].id
  description                  = "From ${each.value.from}"
  ip_protocol                  = "tcp"
  from_port                    = each.value.port
  to_port                      = each.value.port
}

# AWS's own APIs and, for Chroma, its image and packages. The database gets no way out.
resource "aws_vpc_security_group_egress_rule" "https" {
  for_each = toset(["api", "worker", "chroma"])

  security_group_id = aws_security_group.this[each.key].id
  description       = "HTTPS"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = "0.0.0.0/0"
}

resource "aws_vpc_security_group_egress_rule" "runner_image" {
  security_group_id = aws_security_group.this["runner"].id
  description       = "Its image, through jobs_s3"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  prefix_list_id    = aws_vpc_endpoint.jobs_s3.prefix_list_id
}

# Customers' test sites can have any port. The proxy itself refuses every private address.
resource "aws_vpc_security_group_egress_rule" "egress" {
  security_group_id = aws_security_group.this["egress"].id
  description       = "Test sites of customers"
  ip_protocol       = "tcp"
  from_port         = 1
  to_port           = 65535
  cidr_ipv4         = "0.0.0.0/0"
}
