"""Lecture 123: discover Service load-balancer addresses and verify both applications."""
import json
import time

from cloud import ROOT, environment, kubeconfig, run, tool, validate_config
from smoke_deployment import verify


def main():
    config = validate_config(json.loads((ROOT / "deploy/cloud.json").read_text()))
    env = kubeconfig(config)
    end = time.monotonic() + 600
    while True:
        services = json.loads(run([tool("kubectl"), "-n", "healthcare", "get", "services", "-o", "json"],
                                   env=env, capture=True))["items"]
        urls = {}
        for service in services:
            ingress = service.get("status", {}).get("loadBalancer", {}).get("ingress", [])
            if ingress:
                address = ingress[0].get("hostname") or ingress[0].get("ip")
                urls[service["metadata"]["name"]] = "http://" + address
        if {"healthcare-api", "healthcare-gradio"} <= urls.keys():
            break
        if time.monotonic() >= end:
            raise TimeoutError("Both Service load-balancer addresses were not assigned within ten minutes")
        time.sleep(5)
    # Services may receive DNS names before their load balancers are ready.
    while True:
        try:
            result = verify(urls["healthcare-api"], urls["healthcare-gradio"])
            break
        except (ConnectionError, OSError) as error:
            if time.monotonic() >= end:
                raise
            time.sleep(5)
    (ROOT / "outputs/deployment/cloud_endpoints.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Both public Service addresses passed the application checks.")


if __name__ == "__main__":
    main()
