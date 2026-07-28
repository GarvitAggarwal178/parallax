"""Shared reproducibility helpers: config loading/hashing, seeding, env metadata.

Section 6 rule: "Every run: seed + config hash in the output. Non-reproducible
run = discarded run." Every stage script calls run_metadata() and writes it
alongside its output data.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def config_hash(config: dict[str, Any], *extra: Any) -> str:
    """Stable hash of a config dict (+ extra reproducibility-relevant values,
    e.g. the selected sampling_config sub-dict, run_tag)."""
    payload = json.dumps([config, *extra], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        sha = out.stdout.strip()
        return f"{sha}{'-dirty' if dirty.stdout.strip() else ''}"
    except Exception:
        return "unknown"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def gpu_info() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False}
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "total_memory_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1),
        }
    except ImportError:
        return {"available": "torch not installed"}


def package_versions(*names: str) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


def run_metadata(config: dict[str, Any], stage: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "stage": stage,
        "config": config,
        "config_hash": config_hash(config, extra or {}),
        "git_commit": git_commit(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "gpu": gpu_info(),
        "package_versions": package_versions("torch", "vllm", "transformers", "numpy"),
    }
    if extra:
        meta["extra"] = extra
    return meta


def write_meta(meta: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
