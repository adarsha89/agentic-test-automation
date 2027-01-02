# Chroma on one small server. Stopped while the app is not in use (down.sh). Its data is on a
# disk of its own, so the server can be replaced at any time.

data "aws_ssm_parameter" "ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"
}

resource "aws_ebs_volume" "data" {
  availability_zone = var.subnet.zone
  type              = "gp3"
  size              = var.disk_gb
  encrypted         = true
  kms_key_id        = var.kms_key_arn
  tags              = { Name = "${var.name}-data" }

  lifecycle {
    prevent_destroy = true
  }
}

# For a shell through Session Manager: no SSH, no key, no open port.
resource "aws_iam_role" "this" {
  name = var.name
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "session_manager" {
  role       = aws_iam_role.this.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "this" {
  name = var.name
  role = aws_iam_role.this.name
}

resource "aws_instance" "this" {
  ami                    = data.aws_ssm_parameter.ami.insecure_value
  instance_type          = "t4g.small"
  subnet_id              = var.subnet.id
  private_ip             = local.address
  vpc_security_group_ids = [var.security_group_id]
  iam_instance_profile   = aws_iam_instance_profile.this.name
  tags                   = { Name = var.name }

  user_data_replace_on_change = true
  user_data = templatefile("${path.module}/start.sh.tftpl", {
    # how a Nitro server names the disk, whatever order the disks come in
    device = "/dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_${replace(aws_ebs_volume.data.id, "-", "")}"
    image  = var.image
  })

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 1 # the container can't get the server's credentials
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = 10
    encrypted   = true
    kms_key_id  = var.kms_key_arn
  }

  lifecycle {
    ignore_changes = [ami] # a newer one would replace the server on any apply
  }
}

resource "aws_volume_attachment" "data" {
  device_name                    = "/dev/sdf"
  instance_id                    = aws_instance.this.id
  volume_id                      = aws_ebs_volume.data.id
  stop_instance_before_detaching = true
}

locals {
  address = cidrhost(var.subnet.cidr, 10) # fixed, so the worker needs no DNS name for it
}
