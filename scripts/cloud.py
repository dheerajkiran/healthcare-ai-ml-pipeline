"""Plan, provision, publish, deploy, and inspect the course AWS environment.

Every mutation requires an explicit subcommand. Rendering and planning are offline.
The AWS identity must match the account in the reviewed configuration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/deployment"


def validate_config(config):
    required = ("account_id", "region", "github_repository", "bucket", "cluster_name",
                "kubernetes_version", "node_type", "node_count", "api_repository", "gradio_repository", "namespace")
    if any(key not in config for key in required):
        raise ValueError("Cloud configuration is missing required fields")
    if not re.fullmatch(r"\d{12}", config["account_id"]):
        raise ValueError("AWS account_id must contain 12 digits")
    if not re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-\d", config["region"]):
        raise ValueError("Invalid AWS region")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", config["github_repository"]):
        raise ValueError("github_repository must be OWNER/REPOSITORY")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", config["bucket"]):
        raise ValueError("Invalid S3 bucket name")
    if not re.fullmatch(r"1\.\d{2}", config["kubernetes_version"]):
        raise ValueError("Select an explicit EKS minor version")
    if type(config["node_count"]) is not int or not 1 <= config["node_count"] <= 4:
        raise ValueError("Course node_count must be between 1 and 4")
    for key in ("cluster_name", "api_repository", "gradio_repository", "namespace", "node_type"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,100}", config[key]):
            raise ValueError(f"Invalid {key}")
    if config["namespace"] != "healthcare":
        raise ValueError("These manifests use the healthcare namespace")
    return config


def tool(name):
    local = ROOT / ".runtime/bin" / name
    return str(local) if local.is_file() else shutil.which(name) or name


def environment(config):
    env = dict(os.environ)
    local = ROOT / ".runtime/aws"
    if (local / "config").is_file():
        env.update(AWS_CONFIG_FILE=str(local / "config"), AWS_SHARED_CREDENTIALS_FILE=str(local / "credentials"),
                   AWS_LOGIN_CACHE_DIRECTORY=str(local / "login/cache"))
    env.update(AWS_PAGER="", AWS_DEFAULT_REGION=config["region"], AWS_REGION=config["region"])
    if config.get("profile"):
        env["AWS_PROFILE"] = config["profile"]
    else:
        env.pop("AWS_PROFILE", None)
    env["PATH"] = str(ROOT / ".runtime/bin") + os.pathsep + env.get("PATH", "")
    return env


def run(args, env=None, capture=False, stdin=None, cwd=ROOT):
    if not capture:
        print("$", " ".join(map(str, args)), flush=True)
    result = subprocess.run(list(map(str, args)), cwd=cwd, env=env, input=stdin,
                            text=True, capture_output=capture, check=True)
    return result.stdout if capture else None


def aws(config, *args, capture=True):
    command = [tool("aws"), "--region", config["region"]]
    if config.get("profile"):
        command += ["--profile", config["profile"]]
    command += list(args)
    return run(command, environment(config), capture=capture)


def check_identity(config):
    if config["account_id"] == "000000000000" or config["github_repository"] == "OWNER/REPOSITORY":
        raise ValueError("Replace the example account and repository before contacting AWS")
    current = json.loads(aws(config, "sts", "get-caller-identity", "--output", "json"))
    if current["Account"] != config["account_id"]:
        raise ValueError("Authenticated AWS account differs from the reviewed deployment configuration")
    return current


def plan(config):
    config = validate_config(config)
    registry = f"{config['account_id']}.dkr.ecr.{config['region']}.amazonaws.com"
    return {"status": "planned_not_deployed", "account_id": config["account_id"], "region": config["region"],
            "github_repository": config["github_repository"],
            "artifacts": {"bucket": config["bucket"], "dvc_url": f"s3://{config['bucket']}/dvc-store",
                          "versioning": True, "public_access": False},
            "images": {task: f"{registry}/{config[task + '_repository']}" for task in ("api", "gradio")},
            "eks": {"name": config["cluster_name"], "version": config["kubernetes_version"],
                    "managed_nodes": config["node_count"], "node_type": config["node_type"]},
            "public_services": ["healthcare-api", "healthcare-gradio"],
            "ongoing_charges": ["EKS control plane", "EC2 managed nodes and EBS", "two NLBs", "S3/ECR storage and transfer"],
            "mutating_commands": ["provision", "push-artifacts", "deploy"],
            "scope": "Synthetic course application; cloud publication is separate from clinical validation."}


def cluster_spec(config):
    return {"apiVersion": "eksctl.io/v1alpha5", "kind": "ClusterConfig",
            "metadata": {"name": config["cluster_name"], "region": config["region"], "version": config["kubernetes_version"]},
            "iam": {"withOIDC": True},
            "accessConfig": {"authenticationMode": "API_AND_CONFIG_MAP"},
            "managedNodeGroups": [{"name": "course-workers", "instanceType": config["node_type"],
                "desiredCapacity": config["node_count"], "minSize": config["node_count"],
                "maxSize": config["node_count"], "volumeSize": 30, "amiFamily": "AmazonLinux2023"}]}


def configure_dvc(config):
    # Temporary env credentials bridge the CLI browser session to the isolated DVC SDK.
    credentials = json.loads(aws(config, "configure", "export-credentials", "--format", "process"))
    env = environment(config)
    env.update(AWS_ACCESS_KEY_ID=credentials["AccessKeyId"], AWS_SECRET_ACCESS_KEY=credentials["SecretAccessKey"],
               AWS_SESSION_TOKEN=credentials["SessionToken"])
    dvc_python = ROOT / ".runtime/cloud-venv/bin/python"
    if not dvc_python.exists():
        raise ValueError("Install requirements/cloud.txt into .runtime/cloud-venv first")
    url = f"s3://{config['bucket']}/dvc-store"
    run([dvc_python, "-m", "dvc", "remote", "add", "--local", "--force", "s3store", url], env)
    run([dvc_python, "-m", "dvc", "remote", "modify", "--local", "s3store", "region", config["region"]], env)
    return dvc_python, env


def provision(config):
    check_identity(config)
    # Read-only checks stop immediately on account/organization policy denies.
    versions = json.loads(aws(config, "eks", "describe-cluster-versions", "--output", "json"))["clusterVersions"]
    supported = {row["clusterVersion"] for row in versions if row.get("versionStatus") == "STANDARD_SUPPORT"}
    if config["kubernetes_version"] not in supported:
        raise ValueError("Selected EKS version is not in standard support in this region")
    providers = json.loads(aws(config, "iam", "list-open-id-connect-providers", "--output", "json"))
    existing = next((row["Arn"] for row in providers["OpenIDConnectProviderList"]
                     if row["Arn"].endswith("/token.actions.githubusercontent.com")), "")
    parameters = {"BucketName": config["bucket"], "GitHubRepository": config["github_repository"],
        "ClusterName": config["cluster_name"], "APIRepository": config["api_repository"],
        "GradioRepository": config["gradio_repository"], "ExistingOIDCProviderArn": existing}
    stack = config["cluster_name"] + "-artifacts"
    aws(config, "cloudformation", "deploy", "--stack-name", stack,
        "--template-file", str(ROOT / "deploy/resources.yaml"), "--capabilities", "CAPABILITY_IAM",
        "--no-fail-on-empty-changeset", "--parameter-overrides",
        *[f"{key}={value}" for key, value in parameters.items()], capture=False)
    outputs = json.loads(aws(config, "cloudformation", "describe-stacks", "--stack-name", stack,
                             "--query", "Stacks[0].Outputs", "--output", "json"))
    values = {row["OutputKey"]: row["OutputValue"] for row in outputs}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "aws_resources.json").write_text(json.dumps(values, indent=2) + "\n")
    cluster_file = OUTPUT / "eks-cluster.yaml"
    cluster_file.write_text(yaml.safe_dump(cluster_spec(config), sort_keys=False))
    clusters = json.loads(aws(config, "eks", "list-clusters", "--output", "json"))["clusters"]
    if config["cluster_name"] not in clusters:
        run([tool("eksctl"), "create", "cluster", "-f", cluster_file, "--write-kubeconfig=false"], environment(config))
    kube_env = kubeconfig(config)
    run([tool("kubectl"), "apply", "-f", "k8s/namespace.yaml"], kube_env)
    role = values["DeployRoleArn"]
    entries = json.loads(aws(config, "eks", "list-access-entries", "--cluster-name", config["cluster_name"], "--output", "json"))
    if role not in entries["accessEntries"]:
        aws(config, "eks", "create-access-entry", "--cluster-name", config["cluster_name"], "--principal-arn", role)
    aws(config, "eks", "associate-access-policy", "--cluster-name", config["cluster_name"], "--principal-arn", role,
        "--policy-arn", "arn:aws:eks::aws:cluster-access-policy/AmazonEKSEditPolicy",
        "--access-scope", f"type=namespace,namespaces={config['namespace']}")
    print("Provisioned resources. Configure the GitHub roles/variables from outputs/deployment/aws_resources.json.")


def kubeconfig(config):
    path = ROOT / ".runtime/kubeconfig"
    path.parent.mkdir(parents=True, exist_ok=True)
    aws(config, "eks", "update-kubeconfig", "--name", config["cluster_name"], "--kubeconfig", str(path), capture=False)
    env = environment(config)
    env["KUBECONFIG"] = str(path)
    return env


def render(config, api_image, gradio_image):
    for image in (api_image, gradio_image):
        if not re.fullmatch(r"[a-zA-Z0-9._/:-]+@sha256:[0-9a-f]{64}", image):
            raise ValueError("Deployment images must use immutable SHA-256 digests")
    manifests = list(yaml.safe_load_all(run([tool("kubectl"), "kustomize", "k8s/overlays/aws"], capture=True)))
    for item in manifests:
        if item["kind"] == "Deployment":
            image = api_image if item["metadata"]["name"] == "healthcare-api" else gradio_image
            item["spec"]["template"]["spec"]["containers"][0]["image"] = image
    return manifests


def deploy(config, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Deployment requires the exact tested Git commit SHA")
    check_identity(config)
    actual = run(["git", "rev-parse", "HEAD"], capture=True).strip()
    if actual != revision:
        raise ValueError("Checkout differs from the tested CI revision")
    dvc_python, env = configure_dvc(config)
    run([dvc_python, "-m", "dvc", "pull", "-r", "s3store"], env)
    run([sys.executable, "scripts/build_release.py", "--revision", revision])
    registry = f"{config['account_id']}.dkr.ecr.{config['region']}.amazonaws.com"
    password = aws(config, "ecr", "get-login-password").strip()
    run(["docker", "login", "--username", "AWS", "--password-stdin", registry], stdin=password)
    images = {}
    for task in ("api", "gradio"):
        repository = config[task + "_repository"]
        uri = f"{registry}/{repository}"
        found = json.loads(aws(config, "ecr", "batch-get-image", "--repository-name", repository,
                                 "--image-ids", f"imageTag={revision}", "--output", "json"))
        if not found["images"]:
            run(["docker", "build", "--platform", "linux/amd64", "--build-arg", f"VCS_REF={revision}",
                 "-f", f"Dockerfile.{task}", "-t", f"{uri}:{revision}", "."])
            run(["docker", "push", f"{uri}:{revision}"])
        detail = json.loads(aws(config, "ecr", "describe-images", "--repository-name", repository,
            "--image-ids", f"imageTag={revision}", "--output", "json"))["imageDetails"][0]
        images[task] = f"{uri}@{detail['imageDigest']}"
    manifests = render(config, images["api"], images["gradio"])
    manifest_path = OUTPUT / "kubernetes-rendered.yaml"
    manifest_path.write_text(yaml.safe_dump_all(manifests, sort_keys=False))
    kube_env = kubeconfig(config)
    run([tool("kubectl"), "apply", "-f", manifest_path], kube_env)
    for name in ("healthcare-api", "healthcare-gradio"):
        run([tool("kubectl"), "-n", "healthcare", "rollout", "status", "deployment/" + name, "--timeout=600s"], kube_env)
    (OUTPUT / "deployment_receipt.json").write_text(json.dumps({"status": "rollout_verified",
        "revision": revision, "images": images, "account_id": config["account_id"], "region": config["region"]}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "provision", "push-artifacts", "deploy", "status"])
    parser.add_argument("--config", type=Path, default=ROOT / "deploy/cloud.json")
    parser.add_argument("--revision")
    args = parser.parse_args()
    config = validate_config(json.loads(args.config.read_text()))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == "plan":
        result = plan(config)
        (OUTPUT / "cloud_plan.json").write_text(json.dumps(result, indent=2) + "\n")
        (OUTPUT / "eks-cluster.yaml").write_text(yaml.safe_dump(cluster_spec(config), sort_keys=False))
        print(json.dumps(result, indent=2))
    elif args.action == "provision":
        provision(config)
    elif args.action == "push-artifacts":
        check_identity(config)
        python, env = configure_dvc(config)
        run([python, "-m", "dvc", "push", "-r", "s3store"], env)
    elif args.action == "deploy":
        deploy(config, args.revision or "")
    elif args.action == "status":
        check_identity(config)
        run([tool("kubectl"), "-n", "healthcare", "get", "deployments,pods,services", "-o", "wide"], kubeconfig(config))


if __name__ == "__main__":
    main()
