"""Tiled inference shared by both models: tiles -> raw maps -> stitched map -> score."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import merge_run_config
from .data import image_to_tiles, stitch_maps
from .models import EfficientAD, RefAutoencoder
from .utils import torch_load_trusted


@torch.no_grad()
def predict_raw_map(model, arr: np.ndarray, tile: int, stride: int, batch: int,
                    device: torch.device) -> np.ndarray:
    """uint8 HxWx3 image -> stitched raw map (C, H/4, W/4)."""
    tiles, pos = image_to_tiles(arr, tile, stride)
    outs = []
    for i in range(0, len(tiles), batch):
        outs.append(model.raw_maps(tiles[i:i + batch].to(device, non_blocking=True)).float().cpu())
    maps = torch.cat(outs).numpy()
    return stitch_maps(maps, pos, arr.shape[0], arr.shape[1])


def aggregate(anomaly_map: np.ndarray, how: str = "max") -> float:
    if how == "max":
        return float(np.max(anomaly_map))
    if how == "top1pct_mean":
        flat = np.sort(anomaly_map.ravel())
        k = max(1, int(0.01 * flat.size))
        return float(flat[-k:].mean())
    raise ValueError(f"Unknown aggregation {how}")


class Scorer:
    """Wraps a trained model + the run's protocol config."""

    def __init__(self, model, cfg: dict, device: torch.device, meta: dict) -> None:
        self.model = model.to(device).eval()
        self.cfg = cfg
        self.device = device
        self.meta = meta
        self.tile = cfg["data"]["tile_size"]
        self.stride = cfg["data"]["tile_stride"]
        self.batch = cfg["runtime"]["infer_batch_size"]
        self.agg = cfg["scoring"]["aggregation"]

    def raw_map(self, arr: np.ndarray) -> np.ndarray:
        return predict_raw_map(self.model, arr, self.tile, self.stride, self.batch, self.device)

    def anomaly_map(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.combine(self.raw_map(arr)), dtype=np.float32)

    def score(self, arr: np.ndarray) -> float:
        return aggregate(self.anomaly_map(arr), self.agg)


def build_model(model_name: str, cfg: dict):
    if model_name == "efficientad":
        return EfficientAD(cfg["efficientad"]["out_channels"], cfg["data"]["tile_size"])
    if model_name == "refae":
        return RefAutoencoder(cfg["ref_autoencoder"]["latent_channels"])
    raise ValueError(model_name)


def load_scorer(run_dir: str | Path, current_cfg: dict, device: torch.device) -> Scorer:
    ckpt = torch_load_trusted(Path(run_dir) / "model_final.pt")
    cfg = merge_run_config(ckpt["config"], current_cfg)
    model = build_model(ckpt["meta"]["model"], cfg)
    model.load_state_dict(ckpt["state_dict"])
    return Scorer(model, cfg, device, ckpt["meta"])
