"""Small shared helpers: paths, seeding, environment info, atomic saves."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------- run layout
def run_name(model: str, setting: str, seed: int) -> str:
    return f"{model}_{setting}_seed{seed}"


def runs_root(cfg: dict, tag: str | None = None) -> Path:
    root = Path(cfg["project"]["output_root"])
    return root / ("runs" if not tag else f"runs_{tag}")


def run_dir_for(cfg: dict, category: str, model: str, setting: str, seed: int,
                tag: str | None = None) -> Path:
    return runs_root(cfg, tag) / category / run_name(model, setting, seed)


def frozen_protocol_path(cfg: dict) -> Path:
    return Path(cfg["project"]["output_root"]) / "PROTOCOL_FROZEN.json"


# ---------------------------------------------------------------- seeding / device
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("WARNING: CUDA not available, running on CPU (very slow). "
          "In Colab: Runtime > Change runtime type > GPU.")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def env_info(device: torch.device | None = None) -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "numpy": np.__version__,
    }
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    if device is not None and device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / 1024**3, 2)
    else:
        info["gpu"] = None
    return info


# ---------------------------------------------------------------- io
def atomic_torch_save(obj, path: str | Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def torch_load_trusted(path: str | Path, map_location="cpu"):
    """Load our own checkpoints (they contain plain python config dicts)."""
    return torch.load(path, map_location=map_location, weights_only=False)


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path: str | Path):
    with open(path) as f:
        return json.load(f)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
