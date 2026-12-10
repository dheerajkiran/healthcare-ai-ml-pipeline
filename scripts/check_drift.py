"""Query the running local API and save a drift report; never starts retraining."""
import argparse
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["risk", "claim"], default="risk")
    parser.add_argument("--feature", default="length_of_stay_hours")
    parser.add_argument("--window-size", type=int, default=1000)
    args = parser.parse_args()
    response = requests.get("http://127.0.0.1:8000/monitoring/psi", params={
        "model": args.model, "feature": args.feature, "window_size": args.window_size}, timeout=(3, 20))
    response.raise_for_status()
    result = response.json()
    output = ROOT / f"outputs/monitoring/{args.model}_drift_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
