#!/usr/bin/env bash
# Keep this course's temporary AWS sign-in separate from other AWS profiles.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
umask 077
mkdir -p "$project_root/.runtime/aws/login/cache"
export AWS_CONFIG_FILE="$project_root/.runtime/aws/config"
export AWS_SHARED_CREDENTIALS_FILE="$project_root/.runtime/aws/credentials"
export AWS_LOGIN_CACHE_DIRECTORY="$project_root/.runtime/aws/login/cache"
export AWS_PAGER=""
aws_cli="${AWS_CLI_BIN:-$project_root/.runtime/bin/aws}"
if [[ ! -x "$aws_cli" ]]; then
  printf '%s\n' 'AWS CLI v2 is not prepared yet. Install AWS CLI v2.32 or newer, then set AWS_CLI_BIN to its path.' >&2
  exit 1
fi
login_region="${1:-us-east-1}"
"$aws_cli" login --profile healthcare --region "$login_region"
"$aws_cli" sts get-caller-identity --profile healthcare --query '{Account:Account,Arn:Arn}' --output json
printf 'Region: '
"$aws_cli" configure get region --profile healthcare
