output "queue_names" {
  value = { for key, queue in aws_sqs_queue.this : key => queue.name }
}

output "queue_arns" {
  value = { for key, queue in aws_sqs_queue.this : key => queue.arn }
}
