"""Reproduce lectures 35–44 without Jupyter. No external services required."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from src.risk import run_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-iterations", type=int, default=10, choices=range(1, 109), metavar="1–108")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent CV fits; default avoids CPU oversubscription")
    args = parser.parse_args()
    run_all(n_iter=args.tuning_iterations, n_jobs=args.jobs)
