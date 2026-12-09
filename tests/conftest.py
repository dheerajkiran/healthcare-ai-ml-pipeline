"""Keep plotting caches inside the workspace for every test entry point."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("DVC_SITE_CACHE_DIR", str(ROOT / ".runtime/dvc-site-cache"))
