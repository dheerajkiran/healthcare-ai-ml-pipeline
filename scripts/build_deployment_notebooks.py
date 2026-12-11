"""Build the final Docker, CI/CD, and Kubernetes walkthroughs, lectures 99–123."""
from build_notebooks import bootstrap, code, md, write


def main():
    write("12_Docker_and_Image_Publishing.ipynb", [
        md('''# Docker and image publishing — lectures 99–107
The existing risk/claim pipelines now run in two self-contained containers.
This session completes the project locally. AWS publishing is represented by
validated configuration and executable commands, without creating cloud resources.'''), bootstrap(),
        md('''## 99–100 · Container boundaries and configuration
The API owns prediction, preprocessing, validation, and monitoring. Gradio sends
HTTP requests to the API. Inside Compose, `http://api:8000` uses service DNS;
`localhost` would refer to the Gradio container itself. `GRADIO_SERVER_NAME`
selects `0.0.0.0` inside containers while direct local launch defaults to loopback.
Connection/read timeouts remain bounded.'''),
        code('''import json
import pandas as pd
for name in ["Dockerfile.api", "Dockerfile.gradio", "compose.yaml"]:
    print(f"\\n--- {name} ---\\n{(ROOT / name).read_text()}")'''),
        md('''## 101–102 · Separate API and Gradio images
Both images use Python 3.12 to match the serialized model environment. Separate
fully pinned runtime locks preserve model-library versions while leaving training,
Jupyter, DVC, AWS credentials, and MLflow state outside serving images.
The API imports serving-only hashing rather than importing the training stack.
Docker copies explicit files, runs as UID 10001, exposes the application port,
and defines a health check. `.dockerignore` excludes the rest of the workspace.'''),
        md('''## 103 · Offline model loading and release contract
Containers explicitly set `MODEL_SOURCE=local`. SHA-256 checks, fitted feature
order, class vocabulary, training-data identity, and matching monitoring baselines
are verified. No live MLflow server/database is needed for a prediction.
The release fingerprint covers the artifact bytes and model identities; displayed
example probabilities do not change it across numerical platforms.'''),
        code('''from scripts.build_release import build_release
release = build_release(ROOT)
print("Verified bundle:", release["bundle_sha256"])
display(pd.DataFrame([{ "task": task, "version": row["version"],
                       "features": len(row["features"]), "baseline": row["baseline_id"][:12]}
                      for task, row in release["models"].items()]))'''),
        md('''## 104–105 · Compose health and a working two-container path
Compose waits for API health before starting Gradio. Host ports bind loopback;
the API's bounded logs use a named volume. Read-only roots and temporary writable
directories keep runtime state explicit. Docker health checks and Kubernetes
readiness have different responsibilities.

```bash
bash scripts/local_deploy.sh compose
```

The saved test sends real requests, compares probabilities with native pipelines,
invokes both actual Gradio callbacks, rejects invalid input, and queries PSI.
Repeated synthetic example inputs are concentrated test traffic, not a measured
change in a hospital population.'''),
        code('''receipt = json.loads((ROOT / "outputs/deployment/compose_smoke.json").read_text())
assert receipt["status"] == "passed"
display(pd.DataFrame([{ "task": task, "prediction": row["prediction"]["prediction"],
                       "probability": row["prediction"]["confidence"],
                       "UI_matches": row["ui_callback_matches_api"],
                       "PSI_records": row["monitoring"]["records_used"]}
                      for task, row in receipt["tasks"].items()]))
print("Compose API:", receipt["api_url"])
print("Compose UI:", receipt["ui_url"])'''),
        md('''## 106–107 · AWS configuration, ECR tags, and publishing
ECR repositories store images; EKS runs them. The prepared CloudFormation template
defines separate immutable ECR repositories, a private versioned encrypted S3
bucket, and repository-scoped OIDC roles. Runtime model identities are distinct
from Docker tags and image digests.

`scripts/cloud.py` checks the expected AWS account, tags images with the exact
tested commit, obtains ECR credentials through stdin, and deploys immutable image
digests. An explicit organization-policy denial stops provisioning. Offline plans
are labeled `planned_not_deployed`. These files are prepared for future use;
this session's final scope is local only.'''),
        code('''import sys
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from cloud import plan, cluster_spec
config = json.loads((ROOT / "deploy/cloud.example.json").read_text())
cloud_plan = plan(config)
assert cloud_plan["status"] == "planned_not_deployed"
display(pd.Series(cloud_plan))'''),
        md('''## Completed locally through lecture 107
Docker builds and actual two-container behavior are verified. ECR publishing
commands/configuration are implemented; no cloud image push is claimed.
Continue with notebook 13 for CI, DVC S3, Kubernetes, and final application tests.'''),
    ])
    write("13_CICD_Kubernetes_and_Final_Verification.ipynb", [
        md('''# CI/CD, Kubernetes, and final verification — lectures 108–123
The final architecture connects tested code, versioned artifacts, deterministic
serving bundles, image publishing, and deployment health. All execution in this
completion phase stays local; AWS provisioning and GitHub publishing are deferred.'''), bootstrap(),
        md('''## 108–112 · CI gates and meaningful tests
Route tests run without model artifacts and verify status/validation behavior.
Schema tests verify actual field counts, uniqueness, and forbidden outcome columns.
Artifact tests restore/load real pipelines and verify bytes, data identity,
schemas, baselines, and predictions rather than checking only file existence.
Deployment tests enforce local service wiring, trusted event boundaries,
immutable image references, and stopping on identity/policy failures.'''),
        code('''import json
import pandas as pd
for name in ["test_routes.py", "test_schema.py", "test_artifacts.py", "test_deployment.py"]:
    print(name, "exists:", (ROOT / "tests" / name).is_file())
print("Targeted CI command: python -m pytest tests/test_routes.py tests/test_schema.py tests/test_deployment.py -q")'''),
        md('''## 113–114 · Portable CI and the missing-artifact problem
Fresh runners do not have ignored Joblib files or a local MLflow database.
Public pull-request contract tests receive no AWS credentials. A separately
configured main-branch job uses OIDC to restore DVC assets before validating them.
The workflow reports cloud checks as deferred when their configuration is absent.
CD remains gated on successful main-branch push CI, the same repository, explicit
cloud enablement, and required artifact configuration. It checks out the CI run's
`head_sha`, preventing accidental deployment of another commit.'''),
        code('''for name in ["ci.yaml", "cd.yaml"]:
    text = (ROOT / ".github/workflows" / name).read_text()
    print(f"\\n{name}: {len(text.splitlines())} lines")
    print(text[:850])'''),
        md('''## 115–117 · S3 as a DVC remote
A private versioned encrypted S3 bucket stores DVC's content-addressed objects.
The prepared `s3store` remote uses a bucket/prefix and never stores access keys
in Git. CI needs read access to the exact prefix; artifact upload is separate.
The DVC S3 tooling has its own lock/environment because its asynchronous SDK
constraints differ from the fixed training dependencies. The existing local DVC
remote and cache continue working. No S3 push/pull is claimed in this local run.'''),
        code('''import sys
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from cloud import plan, cluster_spec
config = json.loads((ROOT / "deploy/cloud.example.json").read_text())
print("Prepared DVC remote:", plan(config)["artifacts"]["dvc_url"])
print("S3 tooling lock exists:", (ROOT / "requirements/cloud.txt").is_file())'''),
        md('''## 118–120 · Cluster tools and verification
The EKS configuration selects an explicit supported Kubernetes minor version,
managed node count/type, and the EKS API access mechanism. Provisioning validates
identity and version support first. Namespace-scoped deployment access is separate
from infrastructure creation permissions.

For this local completion, OrbStack runs an actual Kubernetes cluster. Kubeconfig
and matching local tools stay under ignored `.runtime/`. Context selection is
explicit, and `scripts/local_deploy.sh kubernetes` refuses unfamiliar/cloud
contexts. Node readiness and deployment rollout are verified locally.'''),
        code('''display(pd.Series(cluster_spec(config)))
local = json.loads((ROOT / "outputs/deployment/kubernetes_smoke.json").read_text())
assert local["status"] == "passed"
print("Verified local API:", local["api_url"])
print("Verified local UI:", local["ui_url"])'''),
        md('''## 121 · Deployments, Services, probes, and DNS
Deployment selectors match pod labels; Services route to named container ports.
The Gradio backend uses `http://healthcare-api` through Kubernetes service DNS.
Startup/readiness check usable models at `/health`; liveness checks `/live`.
The API has one replica because file-based telemetry is per pod, not a global
aggregate. EmptyDir logs survive container restarts within a pod but disappear
with pod replacement. Central telemetry is needed before scaling the monitor.

Base Services are private ClusterIP resources. Loopback port forwarding exposes
them locally. The future AWS overlay adds LoadBalancer Services and was validated
with a server dry-run against the local cluster without changing those Services.'''),
        md('''## 122 · Tested-commit CD and rollout verification
The prepared CD pipeline restores the exact DVC bundle, verifies contracts,
builds image tags from the tested commit, retrieves immutable digests, renders
the Kubernetes manifests, applies them, and waits for rollout. OIDC access is
scoped to the repository's production environment. Actions are pinned to verified
commit IDs. GitHub Actions itself has not run in this local-only session.'''),
        md('''## 123 · Final assignment: exercise both applications
Public addresses come from Service load-balancer status after cloud deployment;
pods do not directly provide public application URLs. Locally, ports 8001 and
7861 forward the actual Kubernetes Services. The saved test exercises both
models, numeric probabilities, validation, Gradio-to-API callbacks, and drift
monitoring. The future cloud verifier discovers both Service addresses and runs
the same application checks after load-balancer readiness.'''),
        code('''display(pd.DataFrame([{ "task": task, "prediction": row["prediction"]["prediction"],
                       "native_probabilities_match": row["matches_native_probabilities"],
                       "UI_callback_matches": row["ui_callback_matches_api"],
                       "PSI_records": row["monitoring"]["records_used"]}
                      for task, row in local["tasks"].items()]))
print("Invalid input status:", local["invalid_input_status"])
assert all(row["ui_callback_matches_api"] for row in local["tasks"].values())
assert local["invalid_input_status"] == 422
print("Scope:", json.loads((ROOT / "outputs/deployment/scope.json").read_text()))'''),
        md('''## Final state
Lectures 1–123 are implemented in code and explained across fourteen notebooks.
Docker and Kubernetes behavior are verified locally. CI/CD, S3/ECR/EKS setup,
policy templates, immutable delivery, and public endpoint verification are ready
for a later authorized cloud run. See `docs/DEPLOYMENT.md` for exact commands,
verification receipts, boundaries, and cleanup instructions.'''),
    ])
    print("Built final Docker and CI/CD/Kubernetes notebooks (99–123).")


if __name__ == "__main__":
    main()
