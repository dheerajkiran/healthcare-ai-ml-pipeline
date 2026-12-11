"""Portable release/deployment boundaries; these tests make no AWS requests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cloud
from monitoring.hashing import hash_input


@pytest.fixture
def config():
    return json.loads((ROOT / "deploy/cloud.example.json").read_text())


def test_cloud_plan_is_offline_and_honest_about_its_status(config, monkeypatch):
    monkeypatch.setattr(cloud, "run", lambda *a, **k: pytest.fail("Planning attempted an external command"))
    result = cloud.plan(config)
    assert result["status"] == "planned_not_deployed"
    assert result["artifacts"]["public_access"] is False
    assert len(result["public_services"]) == 2 and result["ongoing_charges"]


@pytest.mark.parametrize("key,value", [("account_id", "123"), ("region", "us-east-1; bad"),
    ("github_repository", "bad value"), ("bucket", "private bucket"), ("node_count", 0),
    ("node_count", 10), ("node_count", True), ("namespace", "default")])
def test_bad_cloud_targets_are_rejected_before_commands(config, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        cloud.validate_config(config)


def test_account_mismatch_stops_before_resource_mutation(config, monkeypatch):
    config.update(account_id="111111111111", github_repository="owner/project")
    monkeypatch.setattr(cloud, "aws", lambda *a, **k: json.dumps({"Account": "222222222222"}))
    with pytest.raises(ValueError, match="differs"):
        cloud.check_identity(config)


def test_organization_deny_stops_provisioning_without_fallback(config, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "check_identity", lambda *a: None)
    def denied(*args, **kwargs):
        calls.append(args[1:])
        raise subprocess.CalledProcessError(254, ["aws", "eks"], stderr="Explicit organization policy deny")
    monkeypatch.setattr(cloud, "aws", denied)
    monkeypatch.setattr(cloud, "run", lambda *a, **k: pytest.fail("Provisioning continued after an explicit deny"))
    with pytest.raises(subprocess.CalledProcessError):
        cloud.provision(config)
    assert len(calls) == 1 and calls[0][:2] == ("eks", "describe-cluster-versions")


def test_cloud_render_requires_exact_immutable_digests(config):
    with pytest.raises(ValueError, match="digests"):
        cloud.render(config, "healthcare-api:latest", "healthcare-gradio:latest")


def test_kubernetes_service_selectors_ports_and_ui_backend_agree():
    objects = [yaml.safe_load(path.read_text()) for path in (ROOT / "k8s/base").glob("*.yaml")
               if path.name != "kustomization.yaml"]
    deployments = {row["metadata"]["name"]: row for row in objects if row["kind"] == "Deployment"}
    services = {row["metadata"]["name"]: row for row in objects if row["kind"] == "Service"}
    for name, service in services.items():
        pod = deployments[name]["spec"]["template"]
        assert service["spec"]["selector"] == pod["metadata"]["labels"]
        port = service["spec"]["ports"][0]["targetPort"]
        assert port in {item["name"] for item in pod["spec"]["containers"][0]["ports"]}
        assert service["spec"]["type"] == "ClusterIP"
    env = deployments["healthcare-gradio"]["spec"]["template"]["spec"]["containers"][0]["env"]
    assert next(row["value"] for row in env if row["name"] == "FASTAPI_BASE_URL") == "http://healthcare-api"
    assert services["healthcare-api"]["spec"]["ports"][0]["port"] == 80


def test_kubernetes_probe_and_local_telemetry_contract():
    api = yaml.safe_load((ROOT / "k8s/base/api-deployment.yaml").read_text())
    pod = api["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert api["spec"]["replicas"] == 1  # Local bin files must not pretend to aggregate across replicas.
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/live"
    assert pod["securityContext"]["runAsNonRoot"]
    assert container["securityContext"]["readOnlyRootFilesystem"]


def workflow(name):
    return yaml.load((ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)


def test_ci_untrusted_events_do_not_receive_aws_credentials():
    ci = workflow("ci.yaml")
    assert ci["permissions"] == {"contents": "read"}
    privileged = ci["jobs"]["restored-artifacts"]
    assert "github.event_name == 'push'" in privileged["if"]
    assert "refs/heads/main" in privileged["if"]
    assert "vars.DVC_S3_URL" in privileged["if"]
    assert privileged["permissions"]["id-token"] == "write"
    assert "permissions" not in ci["jobs"]["contracts"]


def test_cd_uses_the_tested_commit_and_requires_explicit_cloud_enablement():
    cd = workflow("cd.yaml")
    assert cd["on"]["workflow_run"]["workflows"] == ["CI Pipeline"]
    deploy = cd["jobs"]["deploy"]
    condition = deploy["if"]
    for expected in ["conclusion == 'success'", "event == 'push'", "head_branch == 'main'",
                     "head_repository.full_name == github.repository", "vars.DEPLOY_ENABLED == 'true'",
                     "vars.DVC_S3_URL", "vars.AWS_DVC_ROLE_ARN"]:
        assert expected in condition
    assert deploy["steps"][0]["with"]["ref"] == "${{ github.event.workflow_run.head_sha }}"
    assert deploy["environment"] == "production"
    for job in cd["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert len(step["uses"].split("@")[1]) == 40


def test_cloud_template_scopes_oidc_and_keeps_artifacts_private():
    template = yaml.safe_load((ROOT / "deploy/resources.yaml").read_text())
    resources = template["Resources"]
    properties = resources["Artifacts"]["Properties"]
    assert all(properties["PublicAccessBlockConfiguration"].values())
    assert properties["VersioningConfiguration"]["Status"] == "Enabled"
    for name in ("API", "Gradio"):
        assert resources[name]["Properties"]["ImageTagMutability"] == "IMMUTABLE"
    for name in ("ReadRole", "DeployRole"):
        statement = resources[name]["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
        conditions = statement["Condition"]["StringEquals"]
        assert conditions["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
        assert "${GitHubRepository}" in conditions["token.actions.githubusercontent.com:sub"]["Fn::Sub"]


def test_serving_hash_handles_normalized_numpy_missing_and_date_values():
    payload = {"age": np.int64(52), "date": pd.Timestamp("2026-01-01"), "missing": np.nan}
    canonical = {"age": 52, "date": "2026-01-01T00:00:00", "missing": None}
    expected = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert hash_input(payload) == expected


def test_api_import_does_not_load_training_libraries():
    result = subprocess.run([sys.executable, "-c", "import api.main,sys; assert 'src.risk' not in sys.modules; assert 'xgboost' not in sys.modules"],
                            cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
