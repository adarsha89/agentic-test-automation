output "repository_urls" {
  value = { for name, image in module.image : name => image.repository_url }
}
