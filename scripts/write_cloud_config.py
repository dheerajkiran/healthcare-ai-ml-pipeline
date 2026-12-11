"""Create a validated deployment config from GitHub repository variables."""
import json
import os
from pathlib import Path
import re

from cloud import ROOT, validate_config


def main():
    remote = os.environ.get("DVC_S3_URL", "")
    match = re.fullmatch(r"s3://([a-z0-9.-]+)/dvc-store/?", remote)
    if not match:
        raise ValueError("DVC_S3_URL must be s3://BUCKET/dvc-store")
    config = validate_config({"account_id": os.environ.get("AWS_ACCOUNT_ID", ""), "profile": "",
        "region": os.environ.get("AWS_REGION", ""), "github_repository": os.environ.get("GITHUB_REPOSITORY", ""),
        "bucket": match.group(1), "cluster_name": os.environ.get("EKS_CLUSTER_NAME", ""),
        "kubernetes_version": os.environ.get("EKS_VERSION") or "1.36", "node_type": "t3.large", "node_count": 2,
        "api_repository": "healthcare-api", "gradio_repository": "healthcare-gradio", "namespace": "healthcare"})
    (ROOT / "deploy/cloud.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Validated AWS deployment target from repository variables.")


if __name__ == "__main__":
    main()
