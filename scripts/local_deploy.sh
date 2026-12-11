#!/usr/bin/env bash
# Reproduce the local Docker or Kubernetes deployment without contacting AWS.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
mode="${1:-compose}"
python_bin="${HEALTHCARE_PYTHON:-$project_root/.venv/bin/python}"
"$python_bin" scripts/build_release.py
case "$mode" in
  compose)
    docker compose up --build -d --wait --wait-timeout 240
    "$python_bin" scripts/smoke_deployment.py --label compose
    ;;
  kubernetes)
    kube_config="${HEALTHCARE_KUBECONFIG:-$project_root/.runtime/kubeconfig-local}"
    kube_bin="$project_root/.runtime/bin/kubectl"
    if [[ ! -x "$kube_bin" ]]; then kube_bin="kubectl"; fi
    context_name="$("$kube_bin" --kubeconfig "$kube_config" config current-context)"
    case "$context_name" in
      orbstack|docker-desktop|minikube|kind-healthcare-course) ;;
      *) printf 'Refusing local deployment to context: %s\n' "$context_name" >&2; exit 1 ;;
    esac
    docker compose build
    if [[ "$context_name" == kind-healthcare-course ]]; then
      kind load docker-image --name healthcare-course healthcare-api:local healthcare-gradio:local
    fi
    "$kube_bin" --kubeconfig "$kube_config" apply -f k8s/namespace.yaml
    "$kube_bin" --kubeconfig "$kube_config" apply -k k8s/base
    "$kube_bin" --kubeconfig "$kube_config" -n healthcare rollout restart deployment/healthcare-api deployment/healthcare-gradio
    for name in healthcare-api healthcare-gradio; do
      "$kube_bin" --kubeconfig "$kube_config" -n healthcare rollout status "deployment/$name" --timeout=240s
    done
    printf '%s\n' 'Local Kubernetes rollout verified. Open two terminals for loopback access:'
    printf '%q --kubeconfig %q -n healthcare port-forward --address 127.0.0.1 service/healthcare-api 8001:80\n' "$kube_bin" "$kube_config"
    printf '%q --kubeconfig %q -n healthcare port-forward --address 127.0.0.1 service/healthcare-gradio 7861:80\n' "$kube_bin" "$kube_config"
    printf '%s\n' 'Then run: .venv/bin/python scripts/smoke_deployment.py --api-url http://127.0.0.1:8001 --ui-url http://127.0.0.1:7861 --label kubernetes'
    ;;
  *) printf 'Expected compose or kubernetes, received: %s\n' "$mode" >&2; exit 1 ;;
esac
