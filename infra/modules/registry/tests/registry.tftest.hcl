mock_provider "aws" {}

variables {
  name        = "agentic-qa-test"
  kms_key_arn = "arn:aws:kms:ap-south-1:111122223333:key/11111111-2222-3333-4444-555555555555"
}

run "tags_are_immutable_and_images_scanned" {
  command = apply

  assert {
    condition     = aws_ecr_repository.this.image_tag_mutability == "IMMUTABLE"
    error_message = "A tag must always mean the same image (rollbacks, audits)."
  }
  assert {
    condition     = aws_ecr_repository.this.image_scanning_configuration[0].scan_on_push
    error_message = "Every pushed image must be scanned."
  }
  assert {
    condition     = aws_ecr_repository.this.force_delete == false
    error_message = "By default a destroy must not delete images."
  }
}

run "encrypted_with_the_given_key" {
  command = apply

  assert {
    condition     = aws_ecr_repository.this.encryption_configuration[0].encryption_type == "KMS" && aws_ecr_repository.this.encryption_configuration[0].kms_key == var.kms_key_arn
    error_message = "Images must be encrypted with the customer-managed key when one is given."
  }
}

run "lifecycle_keeps_the_last_images" {
  command = apply

  variables {
    keep_images = 5
  }

  assert {
    condition     = jsondecode(aws_ecr_lifecycle_policy.this.policy).rules[1].selection.countNumber == 5
    error_message = "The lifecycle policy must keep exactly keep_images images."
  }
  assert {
    condition     = jsondecode(aws_ecr_lifecycle_policy.this.policy).rules[0].selection.tagStatus == "untagged"
    error_message = "Untagged images expire first."
  }
}

run "too_few_images_for_rollback_is_rejected" {
  command = plan

  variables {
    keep_images = 1
  }

  expect_failures = [var.keep_images]
}
