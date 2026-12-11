# Final implementation through lecture 123

**Publication update — December 12, 2026:** The completed project has subsequently been pushed to a [private GitHub repository](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline) in separate course phases. The portable CI workflow is triggered by publication; its current status is visible in [GitHub Actions](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/actions). The local completion evidence below records the earlier local-only execution. AWS resources and cloud deployment remain deferred.

The project is complete for the requested **local scope**. Separate API/UI Docker images, Docker Compose, route/schema/artifact tests, release verification, GitHub Actions workflows, private S3/ECR infrastructure templates, EKS configuration, Kubernetes manifests, immutable delivery, and final endpoint checks are implemented. Docker Compose and an actual local Kubernetes cluster are exercised with real model predictions and Gradio callbacks.

AWS provisioning, S3 transfer, ECR publishing, artifact-backed cloud workflow checks, EKS rollout, and public cloud URLs are **deferred**. Prepared files and offline validation do not represent a cloud deployment. No AWS resources were created. The earlier AWS authentication was separate from deployment; credentials remain under ignored `.runtime/`, outside image build contexts and published artifacts.

## Open the running local applications

| Deployment | API and Swagger | Gradio |
|---|---|---|
| Docker Compose | http://127.0.0.1:8000/docs | http://127.0.0.1:7860 |
| Local Kubernetes, with service forwarding running | http://127.0.0.1:8001/docs | http://127.0.0.1:7861 |

Notebook 12 covers lectures 99–107. Notebook 13 covers lectures 108–123, with executed code and saved verification. HTML reading copies are in `outputs/notebook_html/`.

## Docker, lectures 99–107

`Dockerfile.api` copies the two verified complete pipelines, API/monitoring code, schemas, DVC training receipts, and feature baseline. It explicitly selects `MODEL_SOURCE=local`; prediction requires no MLflow database/server. `Dockerfile.gradio` copies the UI and shared Pydantic contracts. Both use Python 3.12, fixed dependency locks, UID/GID 10001, explicit ports, health checks, and an OCI revision label.

`requirements/api.txt` and `requirements/gradio.txt` are derived from the earlier model-compatible pins. Training, plotting, Jupyter, DVC, MLflow, and AWS SDKs stay out of the API runtime. Serving-only canonical hashing preserves the earlier hash contract without importing training modules. `.dockerignore` uses an explicit allowlist; it excludes `.runtime`, credentials, raw datasets, logs, Git metadata, notebooks, and the MLflow store. Only required model/contract files enter the build context.

Gradio binds `0.0.0.0` inside containers. Its backend is configured through `FASTAPI_BASE_URL`; Compose resolves `api` by service DNS. The API retains bounded validation/error handling and real `predict_proba` results. Compose waits for API health before starting Gradio, publishes host ports on loopback, mounts a named log volume, and uses read-only roots with writable temporary directories. [Compose health dependencies](https://docs.docker.com/compose/how-tos/startup-order/).

From the project directory:

```bash
bash scripts/local_deploy.sh compose
docker compose ps
docker compose logs --tail=50 api gradio
```

`scripts/build_release.py` validates the restored data SHA-256, model bytes, request/schema/fitted-feature agreement, 14/18 feature counts, label vocabularies, matching training baselines, and real example predictions. `outputs/deployment/release_manifest.json` records eight artifact hashes and both model identities. The bundle fingerprint excludes timestamp and example probabilities, allowing equivalent numerical platforms to share the same artifact identity.

Containers serve the verified DVC snapshots. Their SHA identifiers are distinct from MLflow numeric versions, commit-based Docker tags, and immutable image digests. The claim model's course use does not change its MLflow promotion status.

## Tests and CI, lectures 108–114

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_routes.py tests/test_schema.py tests/test_deployment.py -q
.venv/bin/python -m pytest tests/test_artifacts.py -q
```

Route tests deliberately run without model files: root/liveness remain available, readiness is 503, invalid bodies are 422, and documentation/route registration are checked. Schema tests validate field meaning, uniqueness, and outcome exclusions. Artifact tests load the actual restored pipelines and require matching data/contracts/baselines and real predictions. Deployment tests check event trust, tested-commit selection, service DNS/ports/selectors, probe behavior, account mismatch, and immediate failure on organization-policy denial.

`.github/workflows/ci.yaml` separates portable contract checks from the privileged artifact gate. Push/PR contract checks need neither AWS nor a registry database. A configured main-branch push can use repository-scoped OIDC to pull S3-backed DVC assets before testing the actual release. When AWS variables are absent, the workflow explicitly reports cloud checks as deferred. Successful portable checks alone do not enable cloud delivery.

The full local regression suite includes earlier saved-data/notebook/registry checks. The smaller fresh CI environment tests the portable contracts; hosted CI does not pretend to have the ignored local MLflow history. `requirements/ci.txt` is independently tested in a fresh environment. Actions are pinned to verified upstream commit IDs.

## DVC S3, lectures 115–117

`deploy/resources.yaml` creates a private, versioned, encrypted S3 bucket with public access blocked and insecure transport denied. Read roles are limited to `dvc-store/*`. A separate uploader identity performs the initial push. S3 versioning helps recover accidental object changes; Git/DVC metadata still identifies the intended artifact versions.

The S3 plugin and asynchronous AWS SDK dependencies cannot share every fixed training dependency. `requirements/cloud.txt` therefore locks a **separate tool environment**, preserving the existing training model versions and `requirements.txt`/DVC lockfile:

```bash
uv venv --python 3.12 .runtime/cloud-venv
uv pip sync --python .runtime/cloud-venv/bin/python requirements/cloud.txt
```

The prepared cloud command adds `s3store` to local DVC configuration without replacing the existing local remote. It passes temporary CLI credentials to the tool subprocess without logging/storing them in source. GitHub OIDC uses temporary environment credentials directly. No S3 operations are performed by the local deployment script.

## Kubernetes locally, lectures 118–121

The verified local cluster is OrbStack. Its kubeconfig is copied privately to `.runtime/kubeconfig-local`; a checksum-verified Kubernetes 1.36.5 client is under `.runtime/bin/`. This avoids relying on the older globally installed client or modifying global tools. The actual local node and rollout state are saved in the deployment verification receipts.

```bash
bash scripts/local_deploy.sh kubernetes
.runtime/bin/kubectl --kubeconfig .runtime/kubeconfig-local -n healthcare get deployments,pods,services
```

The script accepts only known local context names and uses an explicit local kubeconfig. It applies `k8s/namespace.yaml` and `k8s/base/`, restarts the deployments after rebuilding local images, and waits for rollout. Kind users can use the `kind-healthcare-course` context and its image-loading branch; other runtimes may need their normal local image import step. This session verifies OrbStack specifically.

Run the following in two terminals for loopback access:

```bash
.runtime/bin/kubectl --kubeconfig .runtime/kubeconfig-local -n healthcare port-forward --address 127.0.0.1 service/healthcare-api 8001:80
.runtime/bin/kubectl --kubeconfig .runtime/kubeconfig-local -n healthcare port-forward --address 127.0.0.1 service/healthcare-gradio 7861:80
```

Then exercise both applications:

```bash
.venv/bin/python scripts/smoke_deployment.py \
  --api-url http://127.0.0.1:8001 --ui-url http://127.0.0.1:7861 --label kubernetes
```

Deployments match Service selectors and named ports. Gradio calls `http://healthcare-api` over namespace-local service DNS. `/health` checks model readiness; `/live` checks process liveness. Startup probes allow model loading. Pods use non-root identities, restricted capabilities, read-only root filesystems, resource limits, and dedicated writable volumes.

The API intentionally uses **one replica/worker** while telemetry is stored in local files. Multiple replicas would have separate event populations, and a load-balanced PSI request would not represent global traffic. Compose's named volume persists across replacement containers; Kubernetes `emptyDir` logs disappear when a pod is replaced. Use a central event store and durable delivery before treating this monitor as a distributed production service.

The base uses private ClusterIP Services. `k8s/overlays/aws/` adds two LoadBalancer Services for the future course cloud deployment. That overlay is server-dry-run validated locally; the actual local Services remain ClusterIP. A successful local dry run validates Kubernetes admission, not AWS load-balancer provisioning.

## Prepared EKS/CD path, lectures 118–123

`deploy/cloud.example.json` is an example, with a deliberately invalid deployment identity. `scripts/cloud.py plan` renders an offline plan labeled `planned_not_deployed`; it makes no AWS calls. `provision`, `push-artifacts`, and `deploy` are separate explicit actions. Real configuration stays in ignored `deploy/cloud.json`.

The prepared provisioning path validates the expected account, stops on permission/organization denials, checks regional standard-support versions, creates S3/ECR/OIDC resources, creates an EKS managed node group with explicit version and API access mode, creates the namespace, and grants the deployment role namespace-scoped EKS edit access. Infrastructure creation permissions stay separate from the deployment role. Existing organization policy denies cannot be overcome by this code or an additional IAM allow.

`deploy/resources.yaml` is checked locally with CloudFormation lint. Its trust policies restrict OIDC subjects to the repository's main branch for artifact CI and its `production` environment for deployment. It uses immutable ECR tags and retains S3/ECR resources on stack deletion. [GitHub OIDC with AWS](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws).

`.github/workflows/cd.yaml` requires successful CI from a main-branch push in the same repository, configured artifact checks, and `DEPLOY_ENABLED=true`. It checks out the CI run's exact `head_sha`, restores/verifies that commit's DVC bundle, builds Linux amd64 images with the tested commit tag, retrieves immutable digests, renders/apply manifests, and waits for both rollouts. The tested source revision is not replaced with `github.sha` from the later workflow event. Pull-request/fork CI cannot trigger this deployment. [GitHub workflow-run event](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run).

The future `production` environment should restrict deployment to main and use the repository's chosen reviewer policy. Configure these repository variables only when cloud work is authorized:

| Variable | Purpose |
|---|---|
| `DEPLOY_ENABLED` | `true` only when cloud delivery is intended |
| `AWS_ACCOUNT_ID`, `AWS_REGION` | Exact deployment target |
| `AWS_DVC_ROLE_ARN` | OIDC role with prefix-scoped S3 read access |
| `AWS_DEPLOY_ROLE_ARN` | OIDC ECR/S3/EKS deployment role |
| `DVC_S3_URL` | `s3://BUCKET/dvc-store` |
| `EKS_CLUSTER_NAME`, `EKS_VERSION` | Explicit existing cluster and supported minor version |

Example future sequence, **not executed in this local completion**:

```bash
cp deploy/cloud.example.json deploy/cloud.json
# Replace the example fields with the reviewed target.
.venv/bin/python scripts/cloud.py plan
.venv/bin/python scripts/cloud.py provision
.venv/bin/python scripts/cloud.py push-artifacts
# After committing/testing the source, use its actual full Git SHA:
.venv/bin/python scripts/cloud.py deploy --revision FULL_TESTED_COMMIT_SHA
.venv/bin/python scripts/verify_cloud_endpoints.py
```

EKS control planes, EC2/EBS, two NLBs, and artifact storage/transfer incur ongoing charges. The actual target/cost review and cloud execution remain future work. Kubernetes version availability is checked at provisioning time instead of assuming a version remains supported. [EKS version lifecycle](https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions.html).

## Final assignment and evidence, lecture 123

`scripts/smoke_deployment.py` sends ten synthetic examples per task, verifies unique prediction IDs, compares class probabilities with the native saved pipelines, invokes **both actual Gradio callbacks**, checks model identifiers, tests HTTP 422 validation, and queries both PSI endpoints. These tests prove the UI-to-API path, not just that pages load.

`scripts/verify_cloud_endpoints.py` obtains future public addresses from **Service load-balancer status**, waits for readiness, and runs the same checks. Pod descriptions do not directly provide public application URLs. No public endpoint verification is claimed here.

| Artifact | Meaning |
|---|---|
| `outputs/deployment/release_manifest.json` | Verified artifact/data/schema/model/baseline bundle |
| `outputs/deployment/compose_smoke.json` | Real two-container application checks |
| `outputs/deployment/kubernetes_smoke.json` | Real local-cluster application checks |
| `outputs/deployment/local_cluster.json` | Node, deployment, service, version, and admission state |
| `outputs/deployment/verification.json` | Final test/lint/notebook/scope summary |
| `outputs/deployment/scope.json` | Explicit local-only execution boundaries |

Earlier model limitations remain: synthetic retrospective features and uncalibrated probability estimates do not establish clinical/financial readiness. PSI flags input changes and recommends review; deployment does not automatically retrain or promote a model.

## Verified local results

The complete regression suite passed **116 tests**, with one third-party MLflow/SQLAlchemy deprecation warning. All **14 notebooks** retain executed code without saved errors; both final notebooks were executed for this extension. The fresh minimal CI environment passed **25 portable checks**. Actionlint and CloudFormation lint passed, the AWS Kubernetes overlay passed local server admission dry-run, and DVC status is clean.

Both rebuilt Compose applications and both actual local Kubernetes applications passed native probability comparisons, unique prediction IDs, real Gradio callbacks, invalid-input checks, and PSI monitoring. The local client/server versions are Kubernetes 1.36.5 / 1.36.5+orb1. Both deployments have one desired, ready, and updated replica; Services remain private ClusterIP. `outputs/deployment/verification.json` links the evidence. Cloud and hosted workflow execution remain deferred.

## Stop or clean up locally

`docker compose stop` stops the local containers while retaining logs. `docker compose down` removes those containers/network while preserving the named volume. Stop port-forward commands with Ctrl+C. To remove just this project's local Kubernetes resources, explicitly run:

```bash
.runtime/bin/kubectl --kubeconfig .runtime/kubeconfig-local delete namespace healthcare
```

Deleting that namespace loses its pod-local telemetry. No cleanup command is run automatically. Future AWS cleanup must account for load balancers, nodes, control-plane charges, versioned bucket contents, and retained ECR/S3 resources; deleting a CloudFormation stack alone does not remove the retained artifact stores.
