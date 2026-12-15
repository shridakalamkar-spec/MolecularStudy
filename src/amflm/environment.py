"""Capture the software environment next to each run."""

from __future__ import annotations

import importlib.metadata as metadata
import platform
import subprocess
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def capture_environment() -> dict[str, Any]:
    import torch

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "PyYAML",
        "rdkit",
        "torch",
        "transformers",
        "tokenizers",
        "tqdm",
    ]
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "git_commit": _git_commit(),
        "packages": {name: _package_version(name) for name in packages},
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        ),
        "deterministic": False,
    }
    try:
        import rdkit

        info["rdkit_version"] = getattr(rdkit, "__version__", _package_version("rdkit"))
    except Exception:
        info["rdkit_version"] = _package_version("rdkit")
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    else:
        info["gpus"] = []
    return info
