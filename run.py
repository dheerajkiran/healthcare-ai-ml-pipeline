"""Run the recreation from any working directory without opening Jupyter."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

from src.course import run_all

if __name__ == "__main__":
    run_all()
