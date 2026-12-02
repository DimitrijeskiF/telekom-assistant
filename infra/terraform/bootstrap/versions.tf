terraform {
  required_version = ">= 1.11"
  required_providers {
    aws = {
      source = "hashicorp/aws"
      # Pinned below 6.23: newer versions read S3 bucket tags via S3 Control,
      # which AWS Emulator can't serve. See docs/adr/0001. Unpin in phase 7.
      version = ">= 6.0, < 6.23.0"
    }
  }
}
